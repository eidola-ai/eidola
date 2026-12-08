// Paged attention at head dimension 256 (Qwen3.8's full-attention layers, the
// fast profile): FlashInfer's FA2 prefill template (mma.sync tensor cores, not
// tcgen05) with its AttentionSink variant, BF16 Q/KV/O, head_dim_qk =
// head_dim_vo = 256, causal mask. The model has no sinks: the host passes a
// sink of -inf for every head, which leaves every row's running maximum and
// normaliser as they were (`exp2(-inf) = 0`, a scale of `exp2(0) = 1`).
//
// Batch invariance is the structure of `flashinfer_fa2_sink_paged.cu`'s
// global-layer instances, unchanged: one KV warp over 64-key tiles at every
// query tile, keys split at absolute multiples of the chunk size the host
// passes (1,024 keys), each chunk a work item, the partials merged in chunk
// order by the d256 merge instance below, and every entry walking its work list
// from device memory with a fixed grid.
//
// The configuration prologue is the one `nix/render-flashinfer-sink.sh`
// renders for the sink variant: its `PagedParams` and `AttentionSink` do not
// depend on the head dimension, which is a template argument of the kernel
// traits here (its `HEAD_DIM_QK` / `HEAD_DIM_VO` constants are not read).

#include "batch_prefill_config.inc"

#include <flashinfer/attention/cascade.cuh>
#include <flashinfer/attention/prefill.cuh>

#include "eidola_kernel.cuh"

// What a launch takes by value: FlashInfer's parameters and the device word
// holding the number of work items (`EidolaAttnParams`, as the d192/d128
// instances take it).
struct EidolaAttnParamsD256 {
  PagedParams paged;
  const uint32_t* work_items;
};

namespace eidola_fa2_d256 {

using namespace flashinfer;

constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kSmemPerBlockOptin = 227 * 1024;
constexpr uint32_t kKvTile = 64;
constexpr uint32_t kNumMmaKv = kKvTile / 16;

template <uint32_t CTA_TILE_Q, uint32_t WARPS_Q>
struct Shape {
  static constexpr uint32_t MMA_Q = CTA_TILE_Q / (16 * WARPS_Q);
  static_assert(MMA_Q * 16 * WARPS_Q == CTA_TILE_Q, "query tile is whole fragments per warp");
  using KTraits = KernelTraits<MaskMode::kCausal, CTA_TILE_Q, MMA_Q, kNumMmaKv, kHeadDim / 16,
                               kHeadDim / 16, WARPS_Q, /*NUM_WARPS_KV=*/1, POS_ENCODING_MODE,
                               DTypeQ, DTypeKV, DTypeO, float, IdType, AttentionSink,
                               /*ENABLE_FP4_REPACK=*/true>;
  static_assert(!KTraits::IsInvalid(), "FlashInfer rejects this shape");
  static_assert(KTraits::CTA_TILE_KV == kKvTile, "one KV warp of 64-key tiles");
  static constexpr uint32_t kSmemBytes = sizeof(typename KTraits::SharedStoragePaged);
  static_assert(kSmemBytes <= kSmemPerBlockOptin, "shape exceeds the per-block opt-in limit");
};

template <typename KTraits>
__device__ __forceinline__ void run_work_items(const EidolaAttnParamsD256& args, uint8_t* smem) {
  auto& storage = *reinterpret_cast<typename KTraits::SharedStoragePaged*>(smem);
  const uint32_t n = *args.work_items;
  for (uint32_t w = blockIdx.x; w < n; w += gridDim.x) {
    BatchPrefillWithPagedKVCacheDevice<KTraits, /*SAME_KV_STRIDES=*/false>(
        args.paged, storage, threadIdx, w, blockIdx.z, gridDim.z);
    __syncthreads();
  }
}

// head_dim 256, BF16 partials: FlashInfer's VariableLengthMergeStates choice.
constexpr uint32_t kMergeVec = 16 / sizeof(DTypeO) > kHeadDim / 32 ? 16 / sizeof(DTypeO)
                                                                    : kHeadDim / 32;
constexpr uint32_t kMergeBdx = kHeadDim / kMergeVec;
constexpr uint32_t kMergeBdy = 128 / kMergeBdx;
constexpr uint32_t kMergeStages = 4;
constexpr uint32_t kMergeSmem =
    kMergeStages * kMergeBdy * kHeadDim * sizeof(DTypeO) + 128 * sizeof(float);

}  // namespace eidola_fa2_d256

#define EIDOLA_FA2_D256_ENTRY(NAME, TILE, WARPS_Q)                                           \
  using EidolaFa2D256Shape_##NAME = eidola_fa2_d256::Shape<TILE, WARPS_Q>;                   \
  extern "C" __global__ __launch_bounds__(EidolaFa2D256Shape_##NAME::KTraits::NUM_THREADS)   \
      void NAME(const __grid_constant__ EidolaAttnParamsD256 args) {                         \
    extern __shared__ uint8_t smem[];                                                        \
    eidola_fa2_d256::run_work_items<EidolaFa2D256Shape_##NAME::KTraits>(args, smem);         \
  }                                                                                          \
  EIDOLA_KERNEL_META(NAME, 32, WARPS_Q, 1, EidolaFa2D256Shape_##NAME::kSmemBytes, 1, 1, 1,   \
                     sizeof(EidolaAttnParamsD256))

EIDOLA_FA2_D256_ENTRY(eidola_fa2_sink_paged_d256_bf16_q16, 16, 1);
EIDOLA_FA2_D256_ENTRY(eidola_fa2_sink_paged_d256_bf16_q64, 64, 4);

template __global__ void flashinfer::PersistentVariableLengthMergeStatesKernel<
    eidola_fa2_d256::kMergeVec, eidola_fa2_d256::kMergeBdx, eidola_fa2_d256::kMergeBdy,
    eidola_fa2_d256::kMergeStages, DTypeO, DTypeO, IdType>(DTypeO*, float*, IdType*, DTypeO*,
                                                           float*, uint32_t, uint32_t*, uint32_t);

EIDOLA_KERNEL_META(eidola_fa2_merge_states_bf16_d256, eidola_fa2_d256::kMergeBdx,
                   eidola_fa2_d256::kMergeBdy, 1, eidola_fa2_d256::kMergeSmem, 1, 1, 1, 0);

// The merge's four fixed partial lanes and BF16 intermediate rounding, with
// small partial lists read directly into registers and longer lists staged.
// Each lane folds indices
// ty, ty + 4, ...; the four normalized states merge in ascending lane order.
extern "C" __global__ void __launch_bounds__(128)
    eidola_fa2_merge_direct_bf16_d256(
        DTypeO* __restrict__ values, float* __restrict__ scores, IdType* indptr,
        DTypeO* __restrict__ output, float* __restrict__ output_scores,
        uint32_t max_rows, uint32_t* __restrict__ rows_ptr, uint32_t heads) {
  using namespace flashinfer;
  constexpr uint32_t kVec = eidola_fa2_d256::kMergeVec;
  constexpr uint32_t kX = eidola_fa2_d256::kMergeBdx;
  constexpr uint32_t kY = eidola_fa2_d256::kMergeBdy;
  constexpr uint32_t kDim = eidola_fa2_d256::kHeadDim;
  constexpr uint32_t kStages = eidola_fa2_d256::kMergeStages;
  const uint32_t tx = threadIdx.x, ty = threadIdx.y;
  const uint32_t rows = rows_ptr ? *rows_ptr : max_rows;
  extern __shared__ uint8_t smem[];
  DTypeO* v_shared = reinterpret_cast<DTypeO*>(smem);
  float* s_shared = reinterpret_cast<float*>(smem + kStages * kY * kDim * sizeof(DTypeO));
  asm volatile("griddepcontrol.wait;");
  for (uint32_t item = blockIdx.x; item < rows * heads; item += gridDim.x) {
    __syncthreads();
    const uint32_t row = item / heads;
    const uint32_t head = item % heads;
    const uint32_t first = indptr[row];
    const uint32_t count = indptr[row + 1] - first;
    if (count <= 1) {
      if (ty == 0) {
        vec_t<DTypeO, kVec> v;
        if (count == 0) v.fill(DTypeO(0.0f));
        else v.cast_load(values + (first * heads + head) * kDim + tx * kVec);
        v.store(output + item * kDim + tx * kVec);
        if (output_scores != nullptr && tx == 0)
          output_scores[item] = count == 0 ? -math::inf : scores[first * heads + head];
      }
      continue;
    }
    state_t<kVec> state;
    if (count <= kY) {
      if (ty < count) {
        vec_t<float, kVec> v;
        v.cast_load(values + ((first + ty) * heads + head) * kDim + tx * kVec);
        state.merge(v, scores[(first + ty) * heads + head], 1);
      }
    } else {
#pragma unroll
      for (uint32_t iter = 0; iter < kStages; ++iter) {
        cp_async::pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
            v_shared + (iter * kY + ty) * kDim + tx * kVec,
            values + ((first + iter * kY + ty) * heads + head) * kDim + tx * kVec,
            iter * kY + ty < count);
        cp_async::commit_group();
      }
#pragma unroll 4
      for (uint32_t iter = 0; iter < ceil_div(count, kY); ++iter) {
        if (iter % kX == 0) {
          s_shared[ty * kX + tx] = iter * kY + ty * kX + tx < count
              ? scores[(first + iter * kY + ty * kX + tx) * heads + head] : 0.0f;
          __syncthreads();
        }
        cp_async::wait_group<kStages - 1>();
        __syncthreads();
        vec_t<float, kVec> v;
        v.cast_load(v_shared + ((iter % kStages) * kY + ty) * kDim + tx * kVec);
        if (iter * kY + ty < count) state.merge(v, s_shared[(iter % kX) * kY + ty], 1);
        __syncthreads();
        cp_async::pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
            v_shared + ((iter % kStages) * kY + ty) * kDim + tx * kVec,
            values + ((first + (iter + kStages) * kY + ty) * heads + head) * kDim + tx * kVec,
            (iter + kStages) * kY + ty < count);
        cp_async::commit_group();
      }
      cp_async::wait_group<0>();
      __syncthreads();
    }
    state.normalize();
    threadblock_sync_state<kX, kY, kVec>(state, v_shared, s_shared);
    if (ty == 0) {
      state.normalize();
      state.o.cast_store(output + item * kDim + tx * kVec);
      if (output_scores != nullptr && tx == 0) output_scores[item] = state.get_lse();
    }
  }
  asm volatile("griddepcontrol.launch_dependents;");
}
EIDOLA_KERNEL_META(eidola_fa2_merge_direct_bf16_d256, eidola_fa2_d256::kMergeBdx,
                   eidola_fa2_d256::kMergeBdy, 1,
                   eidola_fa2_d256::kMergeSmem,
                   1, 1, 1, 0);
