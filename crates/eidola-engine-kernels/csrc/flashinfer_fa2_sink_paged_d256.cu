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

// FlashInfer's K/V time-sharing at this head dimension: each 64-key tile's V is
// loaded into the K buffer once Q.K^T has read it, and the next tile's K once
// P.V has. The arithmetic is the template's own (compute_qk, update_mdo_states
// and compute_sfm_v over the same tile in the same swizzled layout); only the
// staging changes, halving the K/V shared memory a CTA holds so more one-warp
// CTAs are resident on an SM.
template <typename Base>
struct KvShared : Base {
  static constexpr bool USE_KV_SHARED_SMEM = true;
  static_assert(!Base::USE_VO_SPLIT && !Base::USE_KV_REPACK && Base::NUM_WARPS_KV == 1 &&
                    Base::UPCAST_STRIDE_K == Base::UPCAST_STRIDE_V,
                "one KV warp of 16-bit keys and values of one width");
  struct SharedStoragePaged {
    union {
      struct {
        alignas(16) typename Base::DTypeQ q_smem[Base::CTA_TILE_Q * Base::HEAD_DIM_QK];
        alignas(16) typename Base::DTypeKV k_smem[Base::CTA_TILE_KV * Base::HEAD_DIM_QK];
        alignas(16) typename Base::DTypeKV v_smem[1];
      };
      struct {
        alignas(16) float cta_sync_o_smem[1];
        alignas(16) float2 cta_sync_md_smem[1];
      };
      alignas(16) typename Base::DTypeO smem_o[Base::CTA_TILE_Q * Base::HEAD_DIM_VO];
    };
    __device__ __forceinline__ uint8_t* k_sf_smem_ptr(uint32_t = 0) { return nullptr; }
    __device__ __forceinline__ uint8_t* v_sf_smem_ptr(uint32_t = 0) { return nullptr; }
    __device__ __forceinline__ typename Base::DTypeQ* kv_smem_repack_ptr() { return nullptr; }
    __device__ __forceinline__ typename Base::DTypeQ* p_smem_ptr() { return nullptr; }
    __device__ __forceinline__ float2* vosplit_md_smem_ptr() { return nullptr; }
  };
  using SharedStorage = SharedStoragePaged;
};

// A query tile of CTA_TILE_Q rows over WARPS_Q warps, its K/V buffer time-shared
// (KvShared) or K and V in buffers of their own.
template <uint32_t CTA_TILE_Q, uint32_t WARPS_Q, bool SHARE_KV>
struct Shape {
  static constexpr uint32_t MMA_Q = CTA_TILE_Q / (16 * WARPS_Q);
  static_assert(MMA_Q * 16 * WARPS_Q == CTA_TILE_Q, "query tile is whole fragments per warp");
  using Template = KernelTraits<MaskMode::kCausal, CTA_TILE_Q, MMA_Q, kNumMmaKv, kHeadDim / 16,
                                kHeadDim / 16, WARPS_Q, /*NUM_WARPS_KV=*/1, POS_ENCODING_MODE,
                                DTypeQ, DTypeKV, DTypeO, float, IdType, AttentionSink,
                                /*ENABLE_FP4_REPACK=*/true>;
  static_assert(!Template::IsInvalid(), "FlashInfer rejects this shape");
  using KTraits = std::conditional_t<SHARE_KV, KvShared<Template>, Template>;
  static_assert(KTraits::CTA_TILE_KV == kKvTile, "one KV warp of 64-key tiles");
  static constexpr uint32_t kSmemBytes = sizeof(typename KTraits::SharedStoragePaged);
  static_assert(kSmemBytes <= kSmemPerBlockOptin, "shape exceeds the per-block opt-in limit");
};

// A list pass's shared chunks (`Fa2D256::run_shared`). Request `r` of a list
// pass is one query row; the aligned group of kSharedRows requests from
// `first` shares chunk `chunk` (keys `chunk * 256 ..` of each list) when
//
// - the rows are consecutive queries (`q_indptr`), their partial rows laid out
//   alike (`o_indptr` steps of the first row's chunk count, which every row
//   has), with eight query heads a KV head and 256-key chunks;
// - the chunk is complete in every row and lies below the first row's causal
//   edge as a request of kSharedRows queries over the first row's list (so the
//   64-row tile applies no mask in it, as the 16-row tile applies none);
// - every row's page indices over the chunk are the same words.
//
// The 64-row tile then runs the chunk once as that request: each query's keys,
// 64-key tiles, chunk boundary and partial row are the ones its own work item
// has, so its bits are too. Both launches evaluate this predicate on the same
// memory, so the residual launch skips exactly the work items shared here.
constexpr uint32_t kSharedRows = 8;
constexpr uint32_t kSharedChunks = 9;
constexpr uint32_t kListChunk = 256;

__device__ __forceinline__ bool shared_chunk(const PagedParams& p, uint32_t first,
                                             uint32_t chunk) {
  const auto& kv = p.paged_kv;
  if (chunk >= kSharedChunks || first + kSharedRows > kv.batch_size ||
      uint32_t(p.group_size) != 8 || p.window_left >= 0 ||
      *p.kv_chunk_size_ptr != kListChunk)
    return false;
  const uint32_t page_size = kv.page_size;
  if (page_size != 4 && page_size != 1) return false;
  const uint32_t begin = kv.indptr[first];
  const uint32_t len = (kv.indptr[first + 1] - begin - 1) * page_size + kv.last_page_len[first];
  if (len < (chunk + 1) * kListChunk + kSharedRows - 1) return false;
  const uint32_t parts = (len + kListChunk - 1) / kListChunk;
  for (uint32_t r = 0; r < kSharedRows; ++r) {
    const uint32_t i = first + r;
    const uint32_t n =
        (kv.indptr[i + 1] - kv.indptr[i] - 1) * page_size + kv.last_page_len[i];
    if (p.q_indptr[i] != p.q_indptr[first] + r || p.q_indptr[i + 1] != p.q_indptr[i] + 1 ||
        p.o_indptr[i] != p.o_indptr[first] + r * parts ||
        (n + kListChunk - 1) / kListChunk != parts || n < (chunk + 1) * kListChunk)
      return false;
  }
  const uint32_t pages = kListChunk / page_size;
  bool same = true;
  for (uint32_t j = threadIdx.x; j < pages; j += 32) {
    const uint32_t key = kv.indices[begin + chunk * pages + j];
    for (uint32_t r = 1; r < kSharedRows; ++r)
      same &= kv.indices[kv.indptr[first + r] + chunk * pages + j] == key;
  }
  return __all_sync(0xffffffffu, same);
}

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

#define EIDOLA_FA2_D256_ENTRY(NAME, TILE, WARPS_Q, SHARE_KV)                                 \
  using EidolaFa2D256Shape_##NAME = eidola_fa2_d256::Shape<TILE, WARPS_Q, SHARE_KV>;         \
  extern "C" __global__ __launch_bounds__(EidolaFa2D256Shape_##NAME::KTraits::NUM_THREADS)   \
      void NAME(const __grid_constant__ EidolaAttnParamsD256 args) {                         \
    extern __shared__ uint8_t smem[];                                                        \
    eidola_fa2_d256::run_work_items<EidolaFa2D256Shape_##NAME::KTraits>(args, smem);         \
  }                                                                                          \
  EIDOLA_KERNEL_META(NAME, 32, WARPS_Q, 1, EidolaFa2D256Shape_##NAME::kSmemBytes, 1, 1, 1,   \
                     sizeof(EidolaAttnParamsD256))

// The 16-row tile in both stagings: K/V time-shared (five one-warp CTAs an SM) for
// passes with work enough to fill the device at that residency, and K and V in
// buffers of their own (three an SM), which overlaps each tile's V load with Q.K^T,
// for passes of a few CTAs. Both run the same arithmetic over the same tiles, so the
// host's choice between them changes no bit.
EIDOLA_FA2_D256_ENTRY(eidola_fa2_sink_paged_d256_bf16_q16, 16, 1, true);
EIDOLA_FA2_D256_ENTRY(eidola_fa2_sink_paged_d256_bf16_q16_separate_kv, 16, 1, false);
EIDOLA_FA2_D256_ENTRY(eidola_fa2_sink_paged_d256_bf16_q64, 64, 4, false);

#define EIDOLA_FA2_D256_RESIDUAL(NAME, SHAPE)                                                 \
  extern "C" __global__ __launch_bounds__(32) void NAME(                                     \
      const __grid_constant__ EidolaAttnParamsD256 args) {                                   \
    extern __shared__ uint8_t smem[];                                                        \
    using KTraits = EidolaFa2D256Shape_##SHAPE::KTraits;                                     \
    auto& storage = *reinterpret_cast<typename KTraits::SharedStoragePaged*>(smem);          \
    const uint32_t n = *args.work_items;                                                     \
    for (uint32_t w = blockIdx.x; w < n; w += gridDim.x) {                                   \
      const uint32_t request = args.paged.request_indices[w];                                \
      const uint32_t chunk = args.paged.kv_tile_indices[w];                                  \
      const uint32_t first =                                                                 \
          request / eidola_fa2_d256::kSharedRows * eidola_fa2_d256::kSharedRows;             \
      if (!eidola_fa2_d256::shared_chunk(args.paged, first, chunk)) {                        \
        flashinfer::BatchPrefillWithPagedKVCacheDevice<KTraits, /*SAME_KV_STRIDES=*/false>(  \
            args.paged, storage, threadIdx, w, blockIdx.z, gridDim.z);                       \
      }                                                                                      \
      __syncthreads();                                                                       \
    }                                                                                        \
  }                                                                                          \
  EIDOLA_KERNEL_META(NAME, 32, 1, 1, EidolaFa2D256Shape_##SHAPE::kSmemBytes, 1, 1, 1,        \
                     sizeof(EidolaAttnParamsD256))

// The 16-row tile over a list pass's work items, less those shared below, in each
// staging of the 16-row instances.
EIDOLA_FA2_D256_RESIDUAL(eidola_fa2_sink_paged_d256_bf16_list_residual,
                         eidola_fa2_sink_paged_d256_bf16_q16);
EIDOLA_FA2_D256_RESIDUAL(eidola_fa2_sink_paged_d256_bf16_list_residual_separate_kv,
                         eidola_fa2_sink_paged_d256_bf16_q16_separate_kv);

// Group `blockIdx.x`'s chunk `blockIdx.y` at KV head `blockIdx.z`, when shared:
// one request of kSharedRows queries over the first row's pages, its partial
// rows the group's own (row `r`'s at `o_indptr[first] + r * parts + chunk`).
extern "C" __global__ __launch_bounds__(128)
    void eidola_fa2_sink_paged_d256_bf16_list_shared(
        const __grid_constant__ EidolaAttnParamsD256 args) {
  constexpr uint32_t kRows = eidola_fa2_d256::kSharedRows;
  const uint32_t first = blockIdx.x * kRows, chunk = blockIdx.y;
  if (!eidola_fa2_d256::shared_chunk(args.paged, first, chunk)) return;
  // q_indptr[2], indptr[2], last_page_len, request, qo tile, kv tile, o_indptr[2].
  __shared__ int32_t table[10];
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    table[0] = args.paged.q_indptr[first];
    table[1] = table[0] + kRows;
    table[2] = args.paged.paged_kv.indptr[first];
    table[3] = args.paged.paged_kv.indptr[first + 1];
    table[4] = args.paged.paged_kv.last_page_len[first];
    table[5] = 0;
    table[6] = 0;
    table[7] = chunk;
    table[8] = args.paged.o_indptr[first];
    table[9] = table[8];
  }
  __syncthreads();
  auto p = args.paged;
  p.q_indptr = table;
  p.paged_kv.indptr = table + 2;
  p.paged_kv.last_page_len = table + 4;
  p.paged_kv.batch_size = 1;
  p.request_indices = table + 5;
  p.qo_tile_indices = table + 6;
  p.kv_tile_indices = table + 7;
  p.o_indptr = table + 8;
  p.block_valid_mask = nullptr;
  extern __shared__ uint8_t smem[];
  using KTraits = EidolaFa2D256Shape_eidola_fa2_sink_paged_d256_bf16_q64::KTraits;
  auto& storage = *reinterpret_cast<typename KTraits::SharedStoragePaged*>(smem);
  flashinfer::BatchPrefillWithPagedKVCacheDevice<KTraits, /*SAME_KV_STRIDES=*/false>(
      p, storage, threadIdx, 0, blockIdx.z, gridDim.z);
}
EIDOLA_KERNEL_META(eidola_fa2_sink_paged_d256_bf16_list_shared, 32, 4, 1,
                   EidolaFa2D256Shape_eidola_fa2_sink_paged_d256_bf16_q64::kSmemBytes, 1, 1, 1,
                   sizeof(EidolaAttnParamsD256));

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
