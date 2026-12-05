// The swapped blockwise FP8 GEMM of `cutlass_fp8_blockwise_swap.cu` over a
// group of problems at once, for a mixture of experts: group `e` is expert
// `e`'s weight against the activation rows routed to it,
//
//   D_e[m, n] (bf16) = sum_k (A_e[m, k] * sfa_e[m, k / 128]) * (W_e[n, k] * sfw_e[n / 128, k / 128])
//
// computed transposed as in the swapped kernel: the expert's weight rows fill
// the 128-row side of the tcgen05 MMA and its activation rows the 32-wide
// side. Each group's operands are read through per-group device arrays
// (CUTLASS's pointer-array grouped GEMM): its problem shape (the weight's
// rows N, the expert's row count M_e, K), the pointers to its weight, its
// first activation row, its output's first row and its scales, the strides
// and the scale layouts. A group of no rows has no tiles.
//
//   CUTLASS A = W_e   fp8 e4m3, row-major [N, K]
//   CUTLASS B = A_e   fp8 e4m3, column-major [K, M_e] (activation rows, K-major)
//   CUTLASS D         bf16, column-major [N, M_e] (= row-major [M_e, N]; any row stride)
//   CUTLASS SFA       f32 per 128 × 128 weight block, stored [K / 128][N / 128]
//   CUTLASS SFB       f32 per row and 128-wide K block, stored [K / 128][rows]
//                     with a per-group K-block stride, so a group reads its rows
//                     of one activation-scale array `[K / 128][m_pad]` in place
//
// Per output element the arithmetic is the swapped kernel's: per 128-wide K
// block the MMA's dot of one weight row and one activation row from zero,
// then `acc += (s_w · s_a) · dot` in K block order, then the identity
// epilogue and the BF16 rounding. That a row's output is the same whatever
// rows share its expert's tiles, and the same as the dense swapped kernel
// gives for that row alone, is a fact of the hardware, not of this source:
// `eidola-engine-cuda`'s `tests/qwen4_cutlass.rs` (`fast_moe_configs_agree`)
// asserts it bit for bit.
//
// The scheduler is CUTLASS's persistent group scheduler: a fixed grid (one
// CTA per SM) walks the groups' tiles, so a launch's shape does not depend on
// the routing. One instance, a 32-row activation tile, as an `extern "C"`
// entry equivalent to `cutlass::device_kernel`.

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/detail/blockwise_scale_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

#include "eidola_kernel.cuh"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "the blockwise FP8 GEMM needs a tcgen05 target (sm_100a, sm_103a, or sm_100f)"
#endif

namespace eidola_fp8_blockwise_grouped {

using namespace cute;

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;

using ElementA = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

using ElementB = cutlass::float_e4m3_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

using ElementC = void;
using ElementD = cutlass::bfloat16_t;
using LayoutD = cutlass::layout::ColumnMajor;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = AlignmentD;

using ElementAccumulator = float;
using ElementCompute = float;

using ClusterShape_MNK = Shape<_1, _1, _1>;
using MmaTileShape_MNK = Shape<_128, _32, _128>;

// The swapped kernel's scale configuration: weight scales per 128 × 128,
// activation scales per row and 128 of K, each with its M or N index
// contiguous.
using ScaleConfig = cutlass::detail::Sm100BlockwiseScaleConfig<128, 1, 128>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute, ElementC,
    LayoutD*, AlignmentC, ElementD, LayoutD*, AlignmentD,
    cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, ElementA,
    cute::tuple<LayoutA*, LayoutSFA*>, AlignmentA, ElementB, cute::tuple<LayoutB*, LayoutSFB*>,
    AlignmentB, ElementAccumulator, MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100>::CollectiveOp;

using GemmKernel =
    cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;

}  // namespace eidola_fp8_blockwise_grouped

using EidolaFp8Grouped32 = eidola_fp8_blockwise_grouped::GemmKernel;

extern "C" __global__ void __launch_bounds__(EidolaFp8Grouped32::MaxThreadsPerBlock,
                                             EidolaFp8Grouped32::MinBlocksPerMultiprocessor)
    eidola_cutlass_fp8_blockwise_grouped32_bf16(
        CUTLASS_GRID_CONSTANT EidolaFp8Grouped32::Params const params) {
  extern __shared__ char smem[];
  EidolaFp8Grouped32 op;
  op(params, smem);
}

EIDOLA_KERNEL_META(eidola_cutlass_fp8_blockwise_grouped32_bf16,
                   EidolaFp8Grouped32::MaxThreadsPerBlock, 1, 1,
                   EidolaFp8Grouped32::SharedStorageSize, 1, 1, 1,
                   sizeof(EidolaFp8Grouped32::Params));
