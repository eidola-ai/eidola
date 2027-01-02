// Paged attention with learned sinks and a sliding window (`fa2_sink.cuh`): BF16
// Q/KV/O, head_dim_qk 192 / head_dim_vo 128.

#include "fa2_sink.cuh"

static_assert(HEAD_DIM_QK == 192 && HEAD_DIM_VO == 128, "the rendered configuration's");

// Global layers (split KV, sink in chunk 0) and sliding layers (anchored), at
// query tiles of 16, 64 and 128 rows.
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_bf16_q16, HEAD_DIM_QK, 16, 1, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_bf16_q64, HEAD_DIM_QK, 64, 4, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_bf16_q128, HEAD_DIM_QK, 128, 4, false);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_anchored_bf16_q16, HEAD_DIM_QK, 16, 1, true);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_anchored_bf16_q64, HEAD_DIM_QK, 64, 4, true);
EIDOLA_FA2_SINK_ENTRY(eidola_fa2_sink_paged_anchored_bf16_q128, HEAD_DIM_QK, 128, 4, true);

template __global__ void flashinfer::PersistentVariableLengthMergeStatesKernel<
    eidola_fa2_sink::kMergeVec, eidola_fa2_sink::kMergeBdx, eidola_fa2_sink::kMergeBdy,
    eidola_fa2_sink::kMergeStages, DTypeO, DTypeO, IdType>(DTypeO*, float*, IdType*, DTypeO*,
                                                           float*, uint32_t, uint32_t*, uint32_t);

// The merge kernel's name is mangled; `meta_aliases` in kernels.json binds
// this record to it.
EIDOLA_KERNEL_META(eidola_fa2_merge_states_bf16_d128, eidola_fa2_sink::kMergeBdx,
                   eidola_fa2_sink::kMergeBdy, 1, eidola_fa2_sink::kMergeSmem, 1, 1, 1, 0);
