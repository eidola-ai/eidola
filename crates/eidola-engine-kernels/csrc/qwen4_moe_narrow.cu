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
// Grid (n / 128, slots): block (x, y) is 128 weight rows (outputs `128·x ..`)
// of the `y`-th expert with rows, in expert order, read from the permutation's
// layout (`ends`, as `Qw4MoeGroupsParams`), so the launch's shape depends on
// the row count alone and never on the routing. A block with no expert ends
// at once. One warp group: thread `t` owns weight row `t` of the block (the
// tensor memory's lane `t`) and holds the 16 activation columns' f32
// accumulators.
//
// The operands are swapped as in the grouped instance: the weight's 128 rows
// are the MMA's M, the expert's activation rows its N (16, rows past the run's
// count computed and never stored). Thread 0 streams each 128-wide block of K
// of the weight tile (16 KB) and of the activation rows (2 KB) by TMA through
// a ring of stages; warp 0 issues each block's MMAs (`kind::f8f6f4`, 128 × 16
// × 32, four a block) into one of two tensor-memory accumulators, the next
// block's while the warp group promotes the last. An expert with more than 16
// rows is not one this kernel serves: it raises QW4_STATUS_BAD_GROUPS and
// stores nothing for it.
//
// Two further entries exist for the device test alone, each a different
// arithmetic it must tell apart from the product's: `_unfused` promotes by
// `acc + dot · (sa · sw)` rounded twice, `_reversed` takes the blocks of K
// last first.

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

constexpr int kThreads = 128;
constexpr int kM = 128;       // weight rows a block: the MMA's M
constexpr int kN = 16;        // activation rows: the MMA's N
constexpr int kBK = 128;      // K a stage (one scale block, one 128-byte swizzle row)
constexpr int kStages = 12;
constexpr int kWeightBytes = kM * kBK;
constexpr int kActBytes = kN * kBK;
constexpr int kTmemCols = 32;  // two accumulators of kN columns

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
  float sa[QW4_NARROW_K_BLOCKS_MAX * kN];
  float sw[QW4_NARROW_K_BLOCKS_MAX];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t done[2];
  uint32_t tmem;
  int32_t expert;
  int32_t start;
  int32_t count;
};
// The storage and the slack to align it to 1024 bytes.
constexpr int kSmem = int(sizeof(Storage)) + 1024;

enum Variant { kProduct, kUnfused, kReversed };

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

// The `slot`-th expert with rows, in expert order, by warp `lane`s over `ends`: its
// index, first row and count into `s` (expert −1 when there is none). A run that is
// not inside `0 .. m_pad` is no expert's (the groups' launch raises its status).
__device__ void find_expert(const Qw4MoeNarrowParams& p, Storage& s, uint32_t slot, int lane) {
  constexpr int kPer = int(QW4_EXPERTS_MAX) / 32;
  const int first = lane * kPer;
  int32_t prev = 0;
  if (first > 0 && first - 1 < int(p.experts)) {
    prev = p.ends[first - 1];
  }
  // Expert `e`'s run starts at the end before it rounded up to 128 (−1 after a
  // negative end).
  auto start_after = [](int32_t end) {
    return end < 0 ? -1 : int32_t((uint32_t(end) + 127u) & ~127u);
  };
  uint32_t mask = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = first + i;
    const int32_t end = e < int(p.experts) ? p.ends[e] : prev;
    const int32_t start = start_after(prev);
    if (e < int(p.experts) && start >= 0 && end > start && uint32_t(end) <= p.m_pad) {
      mask |= 1u << i;
    }
    prev = end;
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
  if (lane == 0) {
    s.expert = -1;
    if (slot == 0 && blockIdx.x == 0 && total > p.slots) {
      atomicOr(p.status, QW4_STATUS_BAD_GROUPS);
    }
  }
  __syncwarp();
  if (slot >= before && slot < before + mine) {
    uint32_t m = mask;
    for (uint32_t skip = slot - before; skip > 0; --skip) {
      m &= m - 1;
    }
    const int e = first + __ffs(m) - 1;
    const int32_t start = start_after(e > 0 ? p.ends[e - 1] : 0);
    s.expert = e;
    s.start = start;
    s.count = p.ends[e] - start;
  }
}

template <Variant V>
__device__ void narrow(const Qw4MoeNarrowParams& p) {
  extern __shared__ char smem_raw[];
  const uint32_t off = cast_smem_ptr_to_uint(smem_raw);
  Storage& s = *reinterpret_cast<Storage*>(smem_raw + ((1024u - (off & 1023u)) & 1023u));
  const int tid = int(threadIdx.x);
  const int warp = tid / 32;
  const int kb_count = int(p.k / kBK);
  const int n0 = int(blockIdx.x) * kM;

  if (tid == 0) {
    for (int i = 0; i < kStages; ++i) {
      cutlass::arch::ClusterTransactionBarrier::init(&s.full[i], 1);
    }
    cutlass::arch::ClusterBarrier::init(&s.done[0], 1);
    cutlass::arch::ClusterBarrier::init(&s.done[1], 1);
    cutlass::arch::fence_barrier_init();
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.w_map))
                 : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.a_map))
                 : "memory");
  }
  q4k::pdl_enter();
  if (warp == 1) {
    find_expert(p, s, blockIdx.y, tid & 31);
  }
  __syncthreads();
  const int expert = s.expert;
  if (expert < 0) {
    return;
  }
  const int start = s.start;
  const int count = s.count;
  if (count > kN) {
    if (tid == 0) {
      atomicOr(p.status, QW4_STATUS_BAD_GROUPS);
    }
    return;
  }

  TMEM::Allocator1Sm alloc{};
  if (warp == 0) {
    alloc.allocate(kTmemCols, &s.tmem);
  }
  // The scales of the block's rows: each activation row's per block of K (zero past
  // the run's count), and the weight tile's.
  const int nb = int(p.n / kM);
  for (int i = tid; i < kb_count * kN; i += kThreads) {
    const int b = i / kN;
    const int j = i % kN;
    s.sa[i] = j < count ? p.a_scales[size_t(b) * p.m_pad + size_t(start + j)] : 0.0f;
  }
  for (int b = tid; b < kb_count; b += kThreads) {
    s.sw[b] = p.w_scales[(size_t(expert) * kb_count + b) * nb + blockIdx.x];
  }

  auto block_of = [&](int kb) { return V == kReversed ? kb_count - 1 - kb : kb; };
  const int w_row = expert * int(p.n) + n0;
  auto load = [&](int kb) {
    const int st = kb % kStages;
    const int x = block_of(kb) * kBK;
    cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(&s.full[st],
                                                                  kWeightBytes + kActBytes);
    tma_2d(p.w_map, &s.full[st], s.stage[st].w, x, w_row);
    tma_2d(p.a_map, &s.full[st], s.stage[st].a, x, start);
  };
  if (tid == 0) {
    for (int kb = 0; kb < kb_count && kb < kStages; ++kb) {
      load(kb);
    }
  }
  sync_block();

  TiledMma tiled_mma;
  ThrMMA cta_mma = tiled_mma.get_slice(0);
  // Shapes only: the accumulator's partition is taken from it.
  Tensor gC = make_tensor(make_gmem_ptr(static_cast<float*>(nullptr)),
                          make_layout(make_shape(Int<kM>{}, Int<kN>{}), LayoutRight{}));
  Tensor tCtAcc = cta_mma.make_fragment_C(cta_mma.partition_C(gC));
  auto mma = [&](int kb) {
    const int st = kb % kStages;
    cutlass::arch::ClusterTransactionBarrier::wait(&s.full[st], (kb / kStages) & 1);
    Tensor tCrA = cta_mma.make_fragment_A(
        make_tensor(make_smem_ptr(reinterpret_cast<float_e4m3_t*>(s.stage[st].w)), LayoutSA{}));
    Tensor tCrB = cta_mma.make_fragment_B(
        make_tensor(make_smem_ptr(reinterpret_cast<float_e4m3_t*>(s.stage[st].a)), LayoutSB{}));
    tCtAcc.data() = s.tmem + uint32_t((kb & 1) * kN);
    tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
#pragma unroll
    for (int kk = 0; kk < size<2>(tCrA); ++kk) {
      gemm(tiled_mma, tCrA(_, _, kk), tCrB(_, _, kk), tCtAcc);
      tiled_mma.accumulate_ = UMMA::ScaleOut::One;
    }
    cutlass::arch::umma_arrive(&s.done[kb & 1]);
  };

  float acc[kN];
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    acc[j] = 0.0f;
  }
  // The MMA atoms and their commit elect one lane of a converged warp: warp 0 issues.
  if (warp == 0) {
    __syncwarp();
    mma(0);
  }
  const uint32_t lane_base = uint32_t(warp * 32) << 16;
  for (int kb = 0; kb < kb_count; ++kb) {
    if (warp == 0 && kb + 1 < kb_count) {
      __syncwarp();
      mma(kb + 1);
    }
    cutlass::arch::ClusterBarrier::wait(&s.done[kb & 1], (kb >> 1) & 1);
    tc_after_sync();
    uint32_t r[kN];
    SM100_TMEM_LOAD_32dp32b16x::copy(s.tmem + lane_base + uint32_t((kb & 1) * kN), r[0], r[1],
                                     r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11],
                                     r[12], r[13], r[14], r[15]);
    cutlass::arch::fence_view_async_tmem_load();
    const int b = block_of(kb);
    const float sw = s.sw[b];
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      const float d = __uint_as_float(r[j]);
      const float scale = __fmul_rn(s.sa[b * kN + j], sw);
      acc[j] = V == kUnfused ? __fadd_rn(acc[j], __fmul_rn(d, scale)) : __fmaf_rn(d, scale, acc[j]);
    }
    // Every thread's read of this accumulator and the MMA's of this stage are done
    // before either is written again.
    sync_block();
    if (tid == 0 && kb + kStages < kb_count) {
      load(kb + kStages);
    }
  }

  uint16_t* out = p.out + size_t(start) * p.out_stride + size_t(n0 + tid);
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    if (j < count) {
      out[size_t(j) * p.out_stride] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j]));
    }
  }
  if (warp == 0) {
    alloc.release_allocation_lock();
    alloc.free(s.tmem, kTmemCols);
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
