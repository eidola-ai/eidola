// The dense BF16 GEMM of `cutlass_bf16_gemm.cu` with a BF16 result: the same
// 128 × 128 × 64 tcgen05 instance, its f32 sum rounded once to BF16 (round to
// nearest even) in the epilogue.
//
//   D[m, n] (bf16) = bf16(alpha * sum_k A[m, k] * B[n, k])
//
//   A    bf16, row-major [M, K]      activations
//   B    bf16, column-major [K, N]   weights, i.e. K-major rows of W[n, :]
//   D    bf16, row-major [M, N]
//
// Each output's f32 value is the f32 kernel's (the mainloop, its K loop and
// the scalar are the same types); only the store differs. That the rounded
// store equals rounding the f32 kernel's output, element by element, is
// asserted by `eidola-engine-cuda`'s `tests/qwen4_cutlass.rs`
// (`fast_bf16_configs_agree`), so a projection whose consumer wants BF16
// needs no separate rounding launch.
//
// Qwen4 builds it with grid-dependency control, and each CTA prefetches its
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

namespace eidola_bf16_gemm_bf16out {

using namespace cute;

using ElementA = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

using ElementB = cutlass::bfloat16_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

using ElementC = void;
using ElementD = cutlass::bfloat16_t;
using LayoutD = cutlass::layout::RowMajor;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = AlignmentD;

using ElementAccumulator = float;
using ElementCompute = float;

using MmaTileShape_MNK = Shape<_128, _128, _64>;
using ClusterShape_MNK = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC,
    LayoutD, AlignmentC, ElementD, LayoutD, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, AlignmentA, ElementB,
    LayoutB, AlignmentB, ElementAccumulator, MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                        CollectiveMainloop, CollectiveEpilogue,
                                                        void>;

}  // namespace eidola_bf16_gemm_bf16out

using EidolaBf16GemmBf16 = eidola_bf16_gemm_bf16out::GemmKernel;

extern "C" __global__ void __launch_bounds__(EidolaBf16GemmBf16::MaxThreadsPerBlock,
                                             EidolaBf16GemmBf16::MinBlocksPerMultiprocessor)
    eidola_cutlass_bf16_gemm_bf16(CUTLASS_GRID_CONSTANT EidolaBf16GemmBf16::Params const params) {
  extern __shared__ char smem[];
  q4w::prefetch_weight<EidolaBf16GemmBf16>(params);
  EidolaBf16GemmBf16 op;
  op(params, smem);
}

EIDOLA_KERNEL_META(eidola_cutlass_bf16_gemm_bf16, EidolaBf16GemmBf16::MaxThreadsPerBlock, 1, 1,
                   EidolaBf16GemmBf16::SharedStorageSize, 1, 1, 1,
                   sizeof(EidolaBf16GemmBf16::Params));
