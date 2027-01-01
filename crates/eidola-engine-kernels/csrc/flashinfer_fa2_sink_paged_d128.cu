// Paged attention at head dimension 128 (Muse Glimmer 1.5): `fa2_sink.cuh`'s
// instances over BF16 queries, keys and values of one width. Sliding layers run the
// anchored entries or the window ones (WindowSink) and the merge, global ones the split
// entries and the merge, and the drafter's
// blocks an anchored entry of their own (BlockSink). The model has no
// sinks: the host passes a sink of -inf for every head, which leaves every row's
// running maximum and normaliser as they were (`exp2(-inf) = 0`, a scale of
// `exp2(0) = 1`).

#include "fa2_sink.cuh"

// Global layers (split KV) and sliding layers (anchored), at
// query tiles of 16, 64 and 128 rows.
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_bf16_q16, 128, 16, 1, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_bf16_q64, 128, 64, 4, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_bf16_q128, 128, 128, 4, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_anchored_bf16_q16, 128, 16, 1, true);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_anchored_bf16_q64, 128, 64, 4, true);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_d128_paged_anchored_bf16_q128, 128, 128, 4, true);

namespace eidola_fa2_sink {

// Rows a draft block has.
constexpr uint32_t kDraftRows = 16;

// The drafter's attention. A block's rows see one another both ways, so each row is a
// request of one query whose keys run to the block's last row, and the query rows of a
// launch are whole blocks. Row `r`'s window still ends at its own position: it
// reaches `kDraftRows - 1 - r` keys further back from the last key than the launch's
// window, which is the last row's.
template <uint32_t CTA_TILE_Q, uint32_t CTA_TILE_KV>
struct BlockSink : AnchoredSink<CTA_TILE_Q, CTA_TILE_KV> {
  template <typename Params>
  static __device__ __host__ Params reaching(const Params& params, uint32_t batch_idx) {
    Params p = params;
#ifdef __CUDA_ARCH__
    const uint32_t row = static_cast<uint32_t>(params.q_indptr[batch_idx]) % kDraftRows;
    if (p.window_left >= 0) p.window_left += static_cast<int32_t>(kDraftRows - 1 - row);
#endif
    return p;
  }

  template <typename Params>
  __device__ __host__ BlockSink(const Params& params, uint32_t batch_idx, uint8_t* smem_ptr)
      : AnchoredSink<CTA_TILE_Q, CTA_TILE_KV>(reaching(params, batch_idx), batch_idx, smem_ptr) {}
};

// A sliding window split at fixed positions. The host lists a request's keys from the
// absolute multiple of the chunk size at or below the first one its first row sees, so
// counting chunks from the first listed key (a window as wide as the keys) cuts at absolute
// multiples, and the true window is masked per key. Every row of a request sees a key of
// each of its chunks: the host cuts requests where that would fail.
template <uint32_t CTA_TILE_Q, uint32_t CTA_TILE_KV>
struct WindowSink : AnchoredSink<CTA_TILE_Q, CTA_TILE_KV> {
  template <typename Params>
  static __device__ __host__ Params whole(const Params& params) {
    Params p = params;
    p.partition_kv = false;
    return p;
  }

  template <typename Params>
  __device__ __host__ WindowSink(const Params& params, uint32_t batch_idx, uint8_t* smem_ptr)
      : AnchoredSink<CTA_TILE_Q, CTA_TILE_KV>(whole(params), batch_idx, smem_ptr) {
    this->window_left = this->kv_len;
  }
};

template <uint32_t CTA_TILE_Q, uint32_t WARPS_Q>
struct WindowShape {
  static constexpr uint32_t MMA_Q = CTA_TILE_Q / (16 * WARPS_Q);
  static_assert(MMA_Q * 16 * WARPS_Q == CTA_TILE_Q, "query tile is whole fragments per warp");
  using KTraits =
      KernelTraits<MaskMode::kCausal, CTA_TILE_Q, MMA_Q, kNumMmaKv, 128 / 16, 128 / 16, WARPS_Q,
                   /*NUM_WARPS_KV=*/1, POS_ENCODING_MODE, DTypeQ, DTypeKV, DTypeO, float, IdType,
                   WindowSink<CTA_TILE_Q, kKvTile>, /*ENABLE_FP4_REPACK=*/true>;
  static_assert(!KTraits::IsInvalid(), "FlashInfer rejects this shape");
  static_assert(KTraits::CTA_TILE_KV == kKvTile, "one KV warp of 64-key tiles");
  static constexpr uint32_t kSmemBytes = sizeof(typename KTraits::SharedStoragePaged);
  static_assert(kSmemBytes <= kSmemPerBlockOptin, "shape exceeds the per-block opt-in limit");
};

struct BlockShape {
  using KTraits =
      KernelTraits<MaskMode::kCausal, /*CTA_TILE_Q=*/16, /*NUM_MMA_Q=*/1, kNumMmaKv, 128 / 16,
                   128 / 16, /*NUM_WARPS_Q=*/1, /*NUM_WARPS_KV=*/1, POS_ENCODING_MODE, DTypeQ,
                   DTypeKV, DTypeO, float, IdType, BlockSink<16, kKvTile>,
                   /*ENABLE_FP4_REPACK=*/true>;
  static_assert(!KTraits::IsInvalid(), "FlashInfer rejects this shape");
  static_assert(KTraits::CTA_TILE_KV == kKvTile, "one KV warp of 64-key tiles");
  static constexpr uint32_t kSmemBytes = sizeof(typename KTraits::SharedStoragePaged);
  static_assert(kSmemBytes <= kSmemPerBlockOptin, "shape exceeds the per-block opt-in limit");
};

}  // namespace eidola_fa2_sink

extern "C" __global__ __launch_bounds__(eidola_fa2_sink::BlockShape::KTraits::NUM_THREADS) void
    eidola_fa2_d128_paged_block_bf16_q16(const __grid_constant__ EidolaAttnParams args) {
  extern __shared__ uint8_t smem[];
  eidola_fa2_sink::run_work_items<eidola_fa2_sink::BlockShape::KTraits>(args, smem);
}
EIDOLA_KERNEL_META(eidola_fa2_d128_paged_block_bf16_q16, 32, 1, 1,
                   eidola_fa2_sink::BlockShape::kSmemBytes, 1, 1, 1, sizeof(EidolaAttnParams));

#define EIDOLA_FA2_WINDOW_ENTRY(NAME, TILE, WARPS_Q)                                          \
  extern "C" __global__ __launch_bounds__(                                                    \
      eidola_fa2_sink::WindowShape<TILE, WARPS_Q>::KTraits::NUM_THREADS) void                 \
      NAME(const __grid_constant__ EidolaAttnParams args) {                                   \
    extern __shared__ uint8_t smem[];                                                         \
    eidola_fa2_sink::run_work_items<eidola_fa2_sink::WindowShape<TILE, WARPS_Q>::KTraits>(    \
        args, smem);                                                                          \
  }                                                                                           \
  using EidolaFa2Window_##NAME = eidola_fa2_sink::WindowShape<TILE, WARPS_Q>;                 \
  EIDOLA_KERNEL_META(NAME, 32, WARPS_Q, 1, EidolaFa2Window_##NAME::kSmemBytes, 1, 1, 1,       \
                     sizeof(EidolaAttnParams))
EIDOLA_FA2_WINDOW_ENTRY(eidola_fa2_d128_paged_window_bf16_q16, 16, 1);
EIDOLA_FA2_WINDOW_ENTRY(eidola_fa2_d128_paged_window_bf16_q64, 64, 4);
EIDOLA_FA2_WINDOW_ENTRY(eidola_fa2_d128_paged_window_bf16_q128, 128, 4);

template __global__ void flashinfer::PersistentVariableLengthMergeStatesKernel<
    eidola_fa2_sink::kMergeVec, eidola_fa2_sink::kMergeBdx, eidola_fa2_sink::kMergeBdy,
    eidola_fa2_sink::kMergeStages, DTypeO, DTypeO, IdType>(DTypeO*, float*, IdType*, DTypeO*,
                                                           float*, uint32_t, uint32_t*, uint32_t);

// The merge kernel's name is mangled; `meta_aliases` in kernels.json binds
// this record to it.
EIDOLA_KERNEL_META(eidola_fa2_d128_merge_states_bf16, eidola_fa2_sink::kMergeBdx,
                   eidola_fa2_sink::kMergeBdy, 1, eidola_fa2_sink::kMergeSmem, 1, 1, 1, 0);
