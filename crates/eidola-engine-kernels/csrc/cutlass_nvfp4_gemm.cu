// The NVFP4 by NVFP4 GEMM with a BF16 result (Muse's MLP):
//
//   D[m, n] (bf16) = bf16(alpha * sum_b (sa[m, b] * sw[n, b]) * sum_{k in b} A[m, k] * W[n, k])
//
// over blocks b of 16 consecutive K: both operands are E2M1 codes, two a byte
// with the low nibble first, with one E4M3 scale per row and block. It is
// CUTLASS's block-scaled GEMM on tcgen05's mxf4nvf4 MMA (its example
// 72a_blackwell_nvfp4_bf16_gemm.cu); the scales multiply inside the
// instruction, which takes 64 of K (four blocks) at a time.
//
// Scales are stored interleaved (cutlass/detail/sm100_blockscaled_layout.hpp,
// `Sm1xxBlockScaledConfig<16>`): 512 bytes hold 128 rows by 4 blocks, row r's
// four scales at 16 * (r % 32) + 4 * (r / 32); those chunks run along K first,
// then along the rows, whose count is rounded up to 128.
// `eidola-engine-cuda`'s `cutlass::nvfp4::pack_scales` writes it.
//
// Instances, by which operand fills the MMA's 128-row side and by tile. All
// take K in the same 64-wide steps into one f32 accumulator, in K order. That a
// pair of rows sums to the same bits in every instance is a fact of the
// hardware, not of this source: `eidola-engine-cuda`'s `tests/muse_ops.rs`
// (`fp4_configs_agree`) asserts it.
//
//   swap64    CUTLASS A = W, B = activations, 64 of them a tile; D column-major
//             [N, M] (= row-major [M, N]). For few rows.
//   swap128   the same at 128 activation rows a tile.
//   wide      CUTLASS A = activations, 128 a tile; B = W, 256 rows a tile; D
//             row-major.
//   pair      as wide at 256 by 256, one tile over two SMs of a TPC (a 2 x 1
//             cluster), each loading half of it.

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

#include "eidola_kernel.cuh"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "the NVFP4 GEMM needs a tcgen05 target (sm_100a, sm_103a, or sm_100f)"
#endif

namespace eidola_nvfp4_gemm {

using namespace cute;

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutA = cutlass::layout::RowMajor;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentAB = 128 / 4;

using ElementC = void;
using ElementD = cutlass::bfloat16_t;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

using ElementAccumulator = float;
using ElementCompute = float;

// `TileM`, `TileN`: CUTLASS's tile. `LayoutD`: column-major for the swapped
// operands. `Sms`: the SMs a tile spans, which form its cluster.
template <int TileM, int TileN, class LayoutD, int Sms>
struct Instance {
  using MmaTileShape_MNK = Shape<Int<TileM>, Int<TileN>, _256>;
  using ClusterShape_MNK = Shape<Int<Sms>, _1, _1>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, MmaTileShape_MNK,
      ClusterShape_MNK, cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator,
      ElementCompute, ElementC, LayoutD, AlignmentD, ElementD, LayoutD, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, LayoutA,
      AlignmentAB, ElementB, LayoutB, AlignmentAB, ElementAccumulator, MmaTileShape_MNK,
      ClusterShape_MNK,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                          CollectiveMainloop, CollectiveEpilogue,
                                                          void>;
};

using Rows = cutlass::layout::RowMajor;
using Columns = cutlass::layout::ColumnMajor;

}  // namespace eidola_nvfp4_gemm

using EidolaNvfp4Swap64 =
    eidola_nvfp4_gemm::Instance<128, 64, eidola_nvfp4_gemm::Columns, 1>::GemmKernel;
using EidolaNvfp4Swap128 =
    eidola_nvfp4_gemm::Instance<128, 128, eidola_nvfp4_gemm::Columns, 1>::GemmKernel;
using EidolaNvfp4Wide =
    eidola_nvfp4_gemm::Instance<128, 256, eidola_nvfp4_gemm::Rows, 1>::GemmKernel;
using EidolaNvfp4Pair =
    eidola_nvfp4_gemm::Instance<256, 256, eidola_nvfp4_gemm::Rows, 2>::GemmKernel;

#define EIDOLA_NVFP4_ENTRY(entry, Kernel, Sms)                                                 \
  extern "C" __global__ void __launch_bounds__(Kernel::MaxThreadsPerBlock,                     \
                                               Kernel::MinBlocksPerMultiprocessor)             \
      entry(CUTLASS_GRID_CONSTANT Kernel::Params const params) {                               \
    extern __shared__ char smem[];                                                             \
    Kernel op;                                                                                 \
    op(params, smem);                                                                          \
  }                                                                                            \
  EIDOLA_KERNEL_META(entry, Kernel::MaxThreadsPerBlock, 1, 1, Kernel::SharedStorageSize, Sms, 1, \
                     1, sizeof(Kernel::Params))

EIDOLA_NVFP4_ENTRY(eidola_cutlass_nvfp4_swap64_bf16, EidolaNvfp4Swap64, 1);
EIDOLA_NVFP4_ENTRY(eidola_cutlass_nvfp4_swap128_bf16, EidolaNvfp4Swap128, 1);
EIDOLA_NVFP4_ENTRY(eidola_cutlass_nvfp4_wide_bf16, EidolaNvfp4Wide, 1);
EIDOLA_NVFP4_ENTRY(eidola_cutlass_nvfp4_pair_bf16, EidolaNvfp4Pair, 2);
