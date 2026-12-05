// Tensor-core equality probe for Qwen4's fast profile: the same products on
// tcgen05 (`kind::f16` BF16 and `kind::f8f6f4` e4m3) at several MMA shapes,
// one CTA and a pair of CTAs (`cta_group::2`), and on `mma.sync`, each writing
// its raw f32 accumulators, so the host (`examples/qwen4_mma_probe.rs`) can
// ask whether an element's bits depend on the tile, the operand roles, the CTA
// group or the instruction family. Not used by the engine.
//
// Operands: A `[M, K]` and B `[N, K]`, K contiguous (`ProbeParams`). Each
// tcgen05 entry copies its A and B tiles into shared memory with
// `cooperative_copy` (no TMA), issues the MMAs over one tile of K at a time
// (64 elements for BF16, 128 for e4m3: four instructions, one 128-byte
// swizzle row) and reads the tensor memory back raw: thread `t` of the 128
// reads lane `t`, every column of the MMA's N, into
// `d[((kt · gridDim.x + blockIdx.x) · gridDim.y + blockIdx.y) · 128 · N + t · N + col]`,
// so the host maps lanes to rows (a 64-row MMA does not fill every lane).
// The BF16 entries accumulate over all of K and write once (`kt` = 0); the
// e4m3 entries start every 128-element block from zero and write each block's
// sums (`kt` = the block), the blockwise kernels' per-block MMA products.
//
// Grids (x, y): tcgen05 one CTA (M_total / M, N_total / N); a pair (2 · M_total
// / 256, N_total / N), the two CTAs of a pair adjacent in x. `mma.sync`
// (M_total / 16, N_total / 8), one warp a 16 × 8 tile, dense output
// `d[kt · M_total · N_total + row · N_total + col]`.

#include <cutlass/cutlass.h>
#include <cutlass/arch/barrier.h>
#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/algorithm/cooperative_copy.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#include "eidola_kernel.cuh"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "the probe needs a tcgen05 target (sm_100a, sm_103a, or sm_100f)"
#endif

struct ProbeParams {
  const void* a;
  const void* b;
  float* d;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t pad;
};
static_assert(sizeof(ProbeParams) == 40, "host mirror");

namespace q4probe {

using namespace cute;

constexpr int kThreads = 128;

template <class T, int M, int N, bool Pair>
struct MmaOp;
template <int M, int N>
struct MmaOp<bfloat16_t, M, N, false> {
  using Op = SM100_MMA_F16BF16_SS<bfloat16_t, bfloat16_t, float, M, N, UMMA::Major::K,
                                  UMMA::Major::K>;
};
template <int M, int N>
struct MmaOp<bfloat16_t, M, N, true> {
  using Op = SM100_MMA_F16BF16_2x1SM_SS<bfloat16_t, bfloat16_t, float, M, N, UMMA::Major::K,
                                        UMMA::Major::K>;
};
template <int M, int N>
struct MmaOp<float_e4m3_t, M, N, false> {
  using Op = SM100_MMA_F8F6F4_SS<float_e4m3_t, float_e4m3_t, float, M, N, UMMA::Major::K,
                                 UMMA::Major::K>;
};
template <int M, int N>
struct MmaOp<float_e4m3_t, M, N, true> {
  using Op = SM100_MMA_F8F6F4_2x1SM_SS<float_e4m3_t, float_e4m3_t, float, M, N, UMMA::Major::K,
                                       UMMA::Major::K>;
};

template <class T, int M, int N, bool Pair>
struct Probe {
  using TiledMma = decltype(make_tiled_mma(typename MmaOp<T, M, N, Pair>::Op{}));
  // One 128-byte swizzle row of K.
  static constexpr int kBK = 128 / int(sizeof(T));
  using ShapeA = decltype(partition_shape_A(TiledMma{}, make_shape(Int<M>{}, Int<kBK>{})));
  using ShapeB = decltype(partition_shape_B(TiledMma{}, make_shape(Int<N>{}, Int<kBK>{})));
  using LayoutSA = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<T>{}, ShapeA{}));
  using LayoutSB = decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<T>{}, ShapeB{}));
  struct Storage {
    alignas(1024) ArrayEngine<T, cosize_v<LayoutSA>> a;
    alignas(1024) ArrayEngine<T, cosize_v<LayoutSB>> b;
    alignas(16) uint64_t bar;
    alignas(16) uint32_t tmem;
  };
  // The storage and the slack to align it to 1024 bytes.
  static constexpr int kSmem = int(sizeof(Storage)) + 1024;
};

__device__ __forceinline__ void tc_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

template <bool Pair>
__device__ __forceinline__ void sync_all() {
  if constexpr (Pair) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }
}

template <class T, int M, int N, bool Pair, bool PerBlock>
__device__ void tcgen05_probe(ProbeParams const& p) {
  using P = Probe<T, M, N, Pair>;
  constexpr int kPeers = Pair ? 2 : 1;
  typename P::TiledMma tiled_mma;
  auto tiler = make_shape(Int<M>{}, Int<N>{}, Int<P::kBK>{});

  Tensor mA = make_tensor(make_gmem_ptr(static_cast<T const*>(p.a)),
                          make_layout(make_shape(p.m, p.k), make_stride(p.k, Int<1>{})));
  Tensor mB = make_tensor(make_gmem_ptr(static_cast<T const*>(p.b)),
                          make_layout(make_shape(p.n, p.k), make_stride(p.k, Int<1>{})));
  // Shapes only: the accumulator's partition is taken from it, nothing is written through it.
  Tensor mC = make_tensor(make_gmem_ptr(p.d), make_layout(make_shape(p.m, p.n), make_stride(p.n, Int<1>{})));

  const int peer = Pair ? int(blockIdx.x % 2) : 0;
  auto coord = make_coord(int(blockIdx.x) / kPeers, int(blockIdx.y), _);
  Tensor gA = local_tile(mA, tiler, coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, tiler, coord, Step<X, _1, _1>{});
  Tensor gC = local_tile(mC, tiler, coord, Step<_1, _1, X>{});

  extern __shared__ char smem_raw[];
  const uint32_t off = cast_smem_ptr_to_uint(smem_raw);
  auto& s = *reinterpret_cast<typename P::Storage*>(smem_raw + ((1024u - (off & 1023u)) & 1023u));
  Tensor tCsA = make_tensor(make_smem_ptr(s.a.begin()), typename P::LayoutSA{});
  Tensor tCsB = make_tensor(make_smem_ptr(s.b.begin()), typename P::LayoutSB{});

  ThrMMA cta_mma = tiled_mma.get_slice(peer);
  Tensor tCgA = cta_mma.partition_A(gA);
  Tensor tCgB = cta_mma.partition_B(gB);
  Tensor tCgC = cta_mma.partition_C(gC);
  Tensor tCrA = cta_mma.make_fragment_A(tCsA);
  Tensor tCrB = cta_mma.make_fragment_B(tCsB);
  Tensor tCtAcc = cta_mma.make_fragment_C(tCgC);

  const uint32_t elect = cute::elect_one_sync();
  const int warp = int(threadIdx.x) / 32;
  using Alloc = cute::conditional_t<Pair, TMEM::Allocator2Sm, TMEM::Allocator1Sm>;
  Alloc alloc{};
  if (warp == 0) {
    alloc.allocate(TMEM::Sm100TmemCapacityColumns, &s.tmem);
  }
  if (warp == 0 && elect) {
    cute::initialize_barrier(s.bar, 1);
  }
  tc_before_sync();
  sync_all<Pair>();
  tc_after_sync();
  tCtAcc.data() = s.tmem;

  int phase = 0;
  const int ktiles = size<3>(tCgA);
  tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
  for (int kt = 0; kt < ktiles; ++kt) {
    if constexpr (PerBlock) {
      tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
    }
    cooperative_copy<kThreads>(threadIdx.x, tCgA(_, _, _, kt), tCsA);
    cooperative_copy<kThreads>(threadIdx.x, tCgB(_, _, _, kt), tCsB);
    // The tensor cores read shared memory through the async proxy.
    cutlass::arch::fence_view_async_shared();
    tc_before_sync();
    sync_all<Pair>();
    tc_after_sync();
    if (peer == 0 && warp == 0) {
      for (int kb = 0; kb < size<2>(tCrA); ++kb) {
        gemm(tiled_mma, tCrA(_, _, kb), tCrB(_, _, kb), tCtAcc);
        tiled_mma.accumulate_ = UMMA::ScaleOut::One;
      }
      if constexpr (Pair) {
        cutlass::arch::umma_arrive_multicast_2x1SM(&s.bar, uint16_t(0b11));
      } else {
        cutlass::arch::umma_arrive(&s.bar);
      }
    }
    cute::wait_barrier(s.bar, phase);
    phase ^= 1;
    tc_after_sync();
    if (PerBlock || kt == ktiles - 1) {
      const int slot = PerBlock ? kt : 0;
      float* out = p.d +
                   (size_t(slot * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y) * 128 * N +
                   size_t(threadIdx.x) * N;
      const uint32_t lane = uint32_t(warp * 32) << 16;
#pragma unroll 1
      for (int c = 0; c < N; c += 8) {
        uint32_t r[8];
        SM100_TMEM_LOAD_32dp32b8x::copy(s.tmem + lane + uint32_t(c), r[0], r[1], r[2], r[3],
                                         r[4], r[5], r[6], r[7]);
        cutlass::arch::fence_view_async_tmem_load();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          out[c + j] = __uint_as_float(r[j]);
        }
      }
    }
    // Every read of this tile's shared memory and tensor memory is done before the next
    // tile overwrites them.
    tc_before_sync();
    sync_all<Pair>();
    tc_after_sync();
  }

  if (warp == 0) {
    alloc.release_allocation_lock();
    alloc.free(s.tmem, TMEM::Sm100TmemCapacityColumns);
  }
}

__device__ __forceinline__ uint32_t ld32(const uint8_t* base, size_t byte) {
  return *reinterpret_cast<const uint32_t*>(base + byte);
}

// One warp a 16 x 8 tile, BF16 `m16n8k16`, accumulated over all of K.
__device__ void sync_bf16(ProbeParams const& p) {
  const uint8_t* a = static_cast<const uint8_t*>(p.a);
  const uint8_t* b = static_cast<const uint8_t*>(p.b);
  const int lane = int(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const size_t r0 = size_t(blockIdx.x) * 16 + g;
  const size_t c0 = size_t(blockIdx.y) * 8 + g;
  const size_t k = size_t(p.k);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (size_t k0 = 0; k0 < k; k0 += 16) {
    const uint32_t a0 = ld32(a, (r0 * k + k0 + 2 * t) * 2);
    const uint32_t a1 = ld32(a, ((r0 + 8) * k + k0 + 2 * t) * 2);
    const uint32_t a2 = ld32(a, (r0 * k + k0 + 8 + 2 * t) * 2);
    const uint32_t a3 = ld32(a, ((r0 + 8) * k + k0 + 8 + 2 * t) * 2);
    const uint32_t b0 = ld32(b, (c0 * k + k0 + 2 * t) * 2);
    const uint32_t b1 = ld32(b, (c0 * k + k0 + 8 + 2 * t) * 2);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  const size_t n = size_t(p.n);
  const size_t col = size_t(blockIdx.y) * 8 + 2 * t;
  p.d[r0 * n + col] = acc[0];
  p.d[r0 * n + col + 1] = acc[1];
  p.d[(r0 + 8) * n + col] = acc[2];
  p.d[(r0 + 8) * n + col + 1] = acc[3];
}

// One warp a 16 x 8 tile, e4m3 `m16n8k32`, every 128-element block of K from zero.
__device__ void sync_e4m3(ProbeParams const& p) {
  const uint8_t* a = static_cast<const uint8_t*>(p.a);
  const uint8_t* b = static_cast<const uint8_t*>(p.b);
  const int lane = int(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const size_t r0 = size_t(blockIdx.x) * 16 + g;
  const size_t c0 = size_t(blockIdx.y) * 8 + g;
  const size_t k = size_t(p.k);
  const size_t m = size_t(p.m);
  const size_t n = size_t(p.n);
  const size_t col = size_t(blockIdx.y) * 8 + 2 * t;
  for (size_t blk = 0; blk < k / 128; ++blk) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (size_t k0 = blk * 128; k0 < (blk + 1) * 128; k0 += 32) {
      const uint32_t a0 = ld32(a, r0 * k + k0 + 4 * t);
      const uint32_t a1 = ld32(a, (r0 + 8) * k + k0 + 4 * t);
      const uint32_t a2 = ld32(a, r0 * k + k0 + 16 + 4 * t);
      const uint32_t a3 = ld32(a, (r0 + 8) * k + k0 + 16 + 4 * t);
      const uint32_t b0 = ld32(b, c0 * k + k0 + 4 * t);
      const uint32_t b1 = ld32(b, c0 * k + k0 + 16 + 4 * t);
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, "
          "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float* d = p.d + blk * m * n;
    d[r0 * n + col] = acc[0];
    d[r0 * n + col + 1] = acc[1];
    d[(r0 + 8) * n + col] = acc[2];
    d[(r0 + 8) * n + col + 1] = acc[3];
  }
}

}  // namespace q4probe

#define Q4_PROBE_TC(entry, T, M, N, PAIR, PER_BLOCK)                                         \
  extern "C" __global__ void __launch_bounds__(q4probe::kThreads, 1)                          \
      entry(const __grid_constant__ ProbeParams p) {                                          \
    q4probe::tcgen05_probe<T, M, N, PAIR, PER_BLOCK>(p);                                      \
  }                                                                                           \
  EIDOLA_KERNEL_META(entry, q4probe::kThreads, 1, 1, (q4probe::Probe<T, M, N, PAIR>::kSmem), \
                     ((PAIR) ? 2 : 1), 1, 1, sizeof(ProbeParams))

Q4_PROBE_TC(eidola_qwen4_probe_bf16_m64n8, cute::bfloat16_t, 64, 8, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m64n64, cute::bfloat16_t, 64, 64, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m64n256, cute::bfloat16_t, 64, 256, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m128n16, cute::bfloat16_t, 128, 16, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m128n64, cute::bfloat16_t, 128, 64, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m128n128, cute::bfloat16_t, 128, 128, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_m128n256, cute::bfloat16_t, 128, 256, false, false);
Q4_PROBE_TC(eidola_qwen4_probe_bf16_pair_m256n128, cute::bfloat16_t, 256, 128, true, false);
Q4_PROBE_TC(eidola_qwen4_probe_e4m3_m64n8, cute::float_e4m3_t, 64, 8, false, true);
Q4_PROBE_TC(eidola_qwen4_probe_e4m3_m128n16, cute::float_e4m3_t, 128, 16, false, true);
Q4_PROBE_TC(eidola_qwen4_probe_e4m3_m128n128, cute::float_e4m3_t, 128, 128, false, true);
Q4_PROBE_TC(eidola_qwen4_probe_e4m3_m128n256, cute::float_e4m3_t, 128, 256, false, true);
Q4_PROBE_TC(eidola_qwen4_probe_e4m3_pair_m256n128, cute::float_e4m3_t, 256, 128, true, true);

extern "C" __global__ void __launch_bounds__(32)
    eidola_qwen4_probe_bf16_sync(const __grid_constant__ ProbeParams p) {
  q4probe::sync_bf16(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_probe_bf16_sync, 32, 1, 1, 0, 1, 1, 1, sizeof(ProbeParams));

extern "C" __global__ void __launch_bounds__(32)
    eidola_qwen4_probe_e4m3_sync(const __grid_constant__ ProbeParams p) {
  q4probe::sync_e4m3(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_probe_e4m3_sync, 32, 1, 1, 0, 1, 1, 1, sizeof(ProbeParams));
