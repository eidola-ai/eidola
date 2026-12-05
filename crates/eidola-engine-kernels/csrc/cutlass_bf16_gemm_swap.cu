// The dense BF16 GEMM of `cutlass_bf16_gemm.cu` with its operands swapped, for
// up to 16 activation rows (Qwen4's fast profile at decode sizes):
//
//   D[m, n] = alpha * sum_k A[m, k] * W[n, k]
//
// computed as the transposed product Dᵀ = W · Aᵀ, so the weight's rows fill
// the 128-row side of the tcgen05 MMA and the activation rows its 16-wide
// side. At a few rows the unswapped kernel holds half of each pipeline stage
// for activation rows that are not there; here a stage is a 128 × 64 weight
// block and 16 × 64 of activations, so about twice the stages, and twice the
// weight bytes, stay in flight on each multiprocessor.
//
//   CUTLASS A = W     bf16, row-major [N, K]            (the weight as stored)
//   CUTLASS B = A     bf16, column-major [K, M]         (activation rows, K-major)
//   CUTLASS D         column-major [N, M]               (= row-major [M, N])
//
// Two instances: D in BF16 (each element the f32 sum rounded once, as
// `cutlass_bf16_gemm_bf16out.cu`) and D in f32 (as `cutlass_bf16_gemm.cu`,
// whose ranges of K run as batches of the problem through its L mode).
//
// Per output element the arithmetic is the unswapped kernel's: the MMA's sums
// of one weight row and one activation row over each 64-wide block of K, in K
// order, into one f32 accumulator, then `alpha` and the store. That the tensor
// core's sum is the same whichever operand is which, and whatever the MMA's
// N, is a fact of the hardware, not of this source: `eidola-engine-cuda`'s
// `tests/qwen4_cutlass.rs` (`fast_bf16_configs_agree`) asserts every output's
// bits equal to the unswapped kernels'.
//
// Built with grid-dependency control (`cutlass_pdl`); each CTA prefetches its
// weight tiles before its wait (`qwen4_weight_prefetch.cuh`).

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

#include "eidola_kernel.cuh"
#include "qwen4_weight_prefetch.cuh"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "the BF16 GEMM needs a tcgen05 target (sm_100a, sm_103a, or sm_100f)"
#endif

namespace eidola_bf16_gemm_swap {

using namespace cute;

using ElementA = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

using ElementB = cutlass::bfloat16_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

using ElementC = void;
using LayoutD = cutlass::layout::ColumnMajor;

using ElementAccumulator = float;
using ElementCompute = float;

using MmaTileShape_MNK = Shape<_128, _16, _64>;
using ClusterShape_MNK = Shape<_1, _1, _1>;

template <class ElementD>
struct Instance {
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int AlignmentC = AlignmentD;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTileShape_MNK, ClusterShape_MNK,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute,
      ElementC, LayoutD, AlignmentC, ElementD, LayoutD, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, AlignmentA,
      ElementB, LayoutB, AlignmentB, ElementAccumulator, MmaTileShape_MNK, ClusterShape_MNK,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                          CollectiveMainloop, CollectiveEpilogue,
                                                          void>;
};

}  // namespace eidola_bf16_gemm_swap

using EidolaBf16Swap16Bf16 = eidola_bf16_gemm_swap::Instance<cutlass::bfloat16_t>::GemmKernel;
using EidolaBf16Swap16F32 = eidola_bf16_gemm_swap::Instance<float>::GemmKernel;

#define EIDOLA_BF16_SWAP_ENTRY(entry, Kernel)                                                 \
  extern "C" __global__ void __launch_bounds__(Kernel::MaxThreadsPerBlock,                    \
                                               Kernel::MinBlocksPerMultiprocessor)            \
      entry(CUTLASS_GRID_CONSTANT Kernel::Params const params) {                              \
    extern __shared__ char smem[];                                                            \
    q4w::prefetch_weight<Kernel, q4w::Weight::A>(params);                                     \
    Kernel op;                                                                                \
    op(params, smem);                                                                         \
  }                                                                                           \
  EIDOLA_KERNEL_META(entry, Kernel::MaxThreadsPerBlock, 1, 1, Kernel::SharedStorageSize, 1, 1, \
                     1, sizeof(Kernel::Params))

EIDOLA_BF16_SWAP_ENTRY(eidola_cutlass_bf16_swap16_bf16, EidolaBf16Swap16Bf16);
EIDOLA_BF16_SWAP_ENTRY(eidola_cutlass_bf16_swap16_f32, EidolaBf16Swap16F32);
