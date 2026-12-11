// The Qwen4 sparse-attention indexer's kernels: the raw keys into the X
// region, the group keys compressed from them, the group scores, and the
// selection of the groups a query reads; the page list of the keys a
// selection names, for FA2 and for the exact attention over them in place. Each entry is its body in
// `qwen4_index.cuh` placed on a grid. The compression divides and takes a
// square root and the scores divide, so the fused multiply-adds in this
// image's SASS are ptxas's expansions of those; its PTX holds none
// (`tests/manifest.rs`).
//
// Every entry first waits on the grids before it and then releases the
// kernel after it (`qwen4_pdl.cuh`): the images are launched with
// programmatic dependent launch.
//
// Grids (x, y):
//
// - `eidola_qwen4_index_raw`: (⌈dim / 128⌉, rows), a thread an element.
// - `eidola_qwen4_index_compress`: rows, a block a row; launched
//   after `eidola_qwen4_index_raw` over the same rows.
// - `eidola_qwen4_index_score`: (blocks, rows), a block of 256 sixteen groups
//   at a time, 16 lanes a group, the row's groups strided over its blocks;
//   `eidola_qwen4_index_score_mispaired` the same with another lane tree, for
//   the device test.
// - `eidola_qwen4_index_score_groups`: (blocks, rows), 256 threads, four
//   threads a group at four heads of dimension 128, otherwise one a group.
//   Each row's groups are strided over its blocks.
// - `eidola_qwen4_index_select`: rows, a block of 512 a row.
// - `eidola_qwen4_list_pages`: rows, a block of 128 a row; after
//   `eidola_qwen4_index_select`.
// - `eidola_qwen4_attend_pages`: (q_heads, rows), a block of 256 a query head
//   of a row; after `eidola_qwen4_list_pages`.

#include "eidola_kernel.cuh"
#include "qwen4_pdl.cuh"
#include "qwen4_index.cuh"

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_index_raw(const __grid_constant__ Qw4IndexKeyParams p) {
  q4k::pdl_enter();
  q4k::index_raw_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_raw, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexKeyParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_index_compress(const __grid_constant__ Qw4IndexKeyParams p) {
  q4k::pdl_enter();
  __shared__ q4k::IndexCompressShared sh;
  q4k::index_compress_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_compress, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexKeyParams));

// Retained serial compression for direct device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_index_compress_reference(const __grid_constant__ Qw4IndexKeyParams p) {
  q4k::pdl_enter();
  q4k::index_compress_thread(p, blockIdx.x * q4k::kBlockThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_compress_reference, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexKeyParams));

// Three blocks a multiprocessor (at most 85 registers a thread).
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 3)
    eidola_qwen4_index_score(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreShared sh;
  q4k::index_score_block(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

// The scores with each group's lanes summed in the mispaired tree (`score_tree`):
// not the indexer's arithmetic, for the device test alone.
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 3)
    eidola_qwen4_index_score_mispaired(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreShared sh;
  q4k::index_score_block<true>(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score_mispaired, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

// Retained one-thread-per-group scores for direct device comparisons.
// Two blocks a multiprocessor (128 registers a thread).
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 2)
    eidola_qwen4_index_score_groups_reference(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreGroupsShared sh;
  q4k::index_score_groups_block(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score_groups_reference, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

extern "C" __global__ void __launch_bounds__(q4k::kSelectThreads)
    eidola_qwen4_index_select(const __grid_constant__ Qw4IndexSelectParams p) {
  q4k::pdl_enter();
  __shared__ q4k::SelectShared sh;
  q4k::index_select_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_select, q4k::kSelectThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexSelectParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_list_pages_reference(const __grid_constant__ Qw4ListPagesParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ListPagesShared sh;
  q4k::list_pages_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_list_pages_reference, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4ListPagesParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_attend_pages(const __grid_constant__ Qw4AttendPagesParams p) {
  q4k::pdl_enter();
  __shared__ q4k::PagesAttnShared sh;
  q4k::attend_pages_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_attend_pages, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4AttendPagesParams));

// Four lanes retain the original sixteen partials of a group's dot products.
// Each key load spans one contiguous sector across the four lanes.
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 3)
    eidola_qwen4_index_score_groups(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreGroupsShared sh;
  if (p.heads != 4 || p.dim != 128) {
    q4k::index_score_groups_block(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
    return;
  }
  const uint32_t row = blockIdx.y, t = threadIdx.x, lane = t % 4;
  if (row >= p.rows) return;
  const uint32_t pos = p.positions[row];
  const uint32_t n = pos == QW_NO_TARGET ? 0 : (pos + 1) / p.group;
  if (blockIdx.x == 0 && t == 0 && n > p.score_stride)
    ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
  if (n <= p.budget) return;
  const uint32_t limit = min(n, p.score_stride);
  const uint16_t* q = p.q + static_cast<uint64_t>(row) * p.q_stride;
  for (uint32_t i = t; i < 512; i += 256) sh.q[i] = qwk::bf16_in(q, i);
  __syncthreads();
  const int32_t* table = p.tables + static_cast<uint64_t>(p.row_table[row]) * p.table_stride;
  for (uint32_t g = blockIdx.x * 64 + t / 4; g < limit; g += gridDim.x * 64) {
    const int32_t blk = table[g * p.group / p.block_size];
    float* score = p.scores + static_cast<uint64_t>(row) * p.score_stride + g;
    if (blk < 0) {
      if (lane == 0) {
        ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
        *score = 0.0f;
      }
      continue;
    }
    const uint16_t* key = q4k::score_key(p, blk, g);
    uint2 packed[8];
    QW_UNROLL
    for (uint32_t m = 0; m < 8; ++m)
      packed[m] = *reinterpret_cast<const uint2*>(key + 16 * m + 4 * lane);
    float terms[16] = {};
    const uint32_t mask = __activemask();
    for (uint32_t h = 0; h < 4; ++h) {
      float acc[4] = {};
      QW_UNROLL
      for (uint32_t m = 0; m < 8; ++m) {
        const float4 qv = *reinterpret_cast<const float4*>(sh.q + h * 128 + 16 * m + 4 * lane);
        const float qx[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t bits[2] = {packed[m].x, packed[m].y};
        QW_UNROLL
        for (uint32_t a = 0; a < 4; ++a) {
          const float kv = ds::f32_from_bits(a % 2 == 0 ? bits[a / 2] << 16 : bits[a / 2] & 0xffff0000u);
          const float prod = qx[a] * kv;
          acc[a] = acc[a] + prod;
        }
      }
      QW_UNROLL
      for (uint32_t stride = 2; stride > 0; stride >>= 1) {
        QW_UNROLL
        for (uint32_t a = 0; a < 4; ++a) {
          const float other = __shfl_xor_sync(mask, acc[a], stride);
          acc[a] = (lane & stride) == 0 ? acc[a] + other : other + acc[a];
        }
      }
      const float d = ((acc[0] + acc[2]) + (acc[1] + acc[3])) + 0.0f;
      terms[h] = d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) *score = q4k::pinned_sum_16(terms, 4) / p.root;
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score_groups, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

// Validated pages are cached through the row's final error check, avoiding a
// second table lookup and division for the target and draft list capacities.
extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_list_pages(const __grid_constant__ Qw4ListPagesParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ListPagesShared sh;
  __shared__ uint32_t cached[2052];
  const uint32_t row = blockIdx.x, t = threadIdx.x;
  const int32_t* list = p.groups + static_cast<uint64_t>(row) * p.list_stride;
  const int32_t* table = p.tables + static_cast<uint64_t>(p.row_table[row]) * p.table_stride;
  const uint32_t count = p.counts[row], entry = p.positions[row];
  if (t == 0) sh.bad = 0;
  __syncthreads();
  for (uint32_t e = t; e < count && e < p.list_stride; e += 128)
    if (!q4k::list_entry_ok(list, e, entry, p.group)) atomicOr(&sh.bad, 1u);
  __syncthreads();
  if (t == 0) {
    const uint32_t keys = sh.bad != 0 ? 0 : q4k::list_keys(list, count, p.list_stride, entry, p.group);
    const uint32_t pages = (keys + p.page_size - 1) / p.page_size;
    const bool fits = keys > 0 && p.indptr[row + 1] >= p.indptr[row] &&
        p.indptr[row + 1] - p.indptr[row] == pages;
    sh.pages = fits ? pages : 0;
    sh.bad = fits ? 0 : 1;
  }
  __syncthreads();
  for (uint32_t k = t; k < sh.pages; k += 128) {
    uint32_t page = 0;
    if (!q4k::list_page(p, table, q4k::list_position(list, k * p.page_size, p.group, p.key_off), &page))
      atomicOr(&sh.bad, 1u);
    if (k < 2052) cached[k] = page;
  }
  __syncthreads();
  if (sh.bad != 0) {
    if (t == 0) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
    return;
  }
  uint32_t* out = p.indices + p.indptr[row];
  for (uint32_t k = t; k < sh.pages; k += 128) {
    uint32_t page = 0;
    if (k < 2052) page = cached[k];
    else q4k::list_page(p, table, q4k::list_position(list, k * p.page_size, p.group, p.key_off), &page);
    out[k] = page;
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_list_pages, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4ListPagesParams));
