// Parameter structs of the Qwen4 sparse-attention indexer's kernels, with the
// conventions of `qwen4_abi.cuh`; mirrored by `eidola-engine-cuda`'s
// `src/qwen4/abi.rs`.
//
// The indexer's region of the KV cache (X) shares the K/V pool's block ids:
// per block of `block_size` positions and per layer, the raw keys
// `[block_size, dim]` then the compressed keys `[block_size / group, dim]`,
// BF16, at `(block · layers + layer) · (block_size + block_size / group) ·
// dim`. A row's sequence maps logical block `b` (positions `b · block_size
// ..`) to `tables[row · table_stride + b]`. A group never crosses a block
// (`block_size` is a multiple of `group`). A row at position `QW_NO_TARGET`
// writes nothing and selects nothing.
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen_abi.cuh"

// A block the table does not map, or a score or list row too short for the
// row's groups (nothing is read or written there).
constexpr uint32_t QW4_STATUS_BAD_INDEX = 0x2000u;

// Most index heads, and the widest index head.
constexpr uint32_t QW4_INDEX_HEADS_MAX = 16;
constexpr uint32_t QW4_INDEX_DIM_MAX = 128;
// Most positions a group compresses.
constexpr uint32_t QW4_INDEX_GROUP_MAX = 16;

// The indexer's keys (`attention::attention_mix`'s key compression):
// `eidola_qwen4_index_raw` writes each row's raw key into its position's raw
// slot; `eidola_qwen4_index_compress`, launched after it, on each row whose
// position `t` closes a group (`(t + 1) % group == 0`, first position
// `f = t + 1 − group`) writes that group's key
// `RoPE_f(zrms(bf16(Σ raw_{f..=t} / group); norm))` (the sum in the pinned
// order over positions ascending, `rotary` leading dimensions rotated by the
// tables' row `f`) into the group's compressed slot.
struct Qw4IndexKeyParams {
  const uint16_t* raw;        // [rows, raw_stride]: this step's raw keys
  uint16_t* x;                // the X region
  const int32_t* tables;      // [rows, table_stride]
  const uint32_t* positions;  // [rows]
  const float* norm;          // [dim]: `1 + w`
  const float* rope_cos;      // [positions, rotary]
  const float* rope_sin;      // [positions, rotary]
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  uint32_t rows;
  uint32_t dim;
  uint32_t raw_stride;
  uint32_t table_stride;
  uint32_t layer;
  uint32_t layers;
  uint32_t block_size;
  uint32_t group;
  uint32_t rotary;
  float eps;
};
QW_ABI_STRUCT(Qw4IndexKeyParams, 104);
QW_ABI_FIELD(Qw4IndexKeyParams, rows, 64);
QW_ABI_FIELD(Qw4IndexKeyParams, eps, 100);

// The indexer's scores: for a row at position `t`, each of its
// `n = ⌊(t + 1) / group⌋` complete groups `g` scores
// `(Σ_h relu(q_h · K_g)) / root` (`tensor::dot`'s order, the heads in the
// pinned order from +0), into `scores[row · score_stride + g]`. A group whose
// block the table does not map scores +0.
struct Qw4IndexScoreParams {
  const uint16_t* q;          // [rows, q_stride]: head h at h · dim
  const uint16_t* x;          // the X region
  const int32_t* tables;      // [rows, table_stride]
  const uint32_t* positions;  // [rows]
  float* scores;              // [rows, score_stride]
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  uint32_t rows;
  uint32_t heads;
  uint32_t dim;
  uint32_t q_stride;
  uint32_t table_stride;
  uint32_t layer;
  uint32_t layers;
  uint32_t block_size;
  uint32_t group;
  uint32_t score_stride;
  float root;                 // `√dim`, rounded to f32
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4IndexScoreParams, 96);
QW_ABI_FIELD(Qw4IndexScoreParams, rows, 48);
QW_ABI_FIELD(Qw4IndexScoreParams, root, 88);

// The indexer's selection (`attention::select_groups`, `selected_positions`):
// for a row at `t` with `n` complete groups, every group when `n ≤ budget`,
// else the `budget` best under `f32::total_cmp` descending, ties to the lower
// group; ascending into `groups[row · list_stride ..]`, then the open group
// `n` when `(t + 1) % group ≠ 0` (its positions `n · group ..= t`). `counts[row]`
// is the entries written; the rest of the row's list is −1.
struct Qw4IndexSelectParams {
  const float* scores;        // [rows, score_stride]
  const uint32_t* positions;  // [rows]
  int32_t* groups;            // [rows, list_stride]
  uint32_t* counts;           // [rows]
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  uint32_t rows;
  uint32_t group;
  uint32_t budget;
  uint32_t score_stride;
  uint32_t list_stride;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4IndexSelectParams, 64);
QW_ABI_FIELD(Qw4IndexSelectParams, rows, 40);
QW_ABI_FIELD(Qw4IndexSelectParams, list_stride, 56);

// The keys a selection names (`attention_mix`'s attended positions): for a row
// at entry `t` whose list (`Qw4IndexSelectParams`' output) holds `count`
// groups, key `i` is entry `list[i / group] · group + i % group`, for every
// `i` below `(count − 1) · group + min(group, t + 1 − list[count − 1] · group)`
// (each group whole but the last, which stops at `t`); ascending entries. Its
// KV lies at storage position `entry + key_off` of the KV pool
// (`QwKvWriteParams`' layout, `block_size` positions a block), which the
// row's table maps a unit of `unit` positions at a time: logical unit `j`
// (positions `j · unit ..`) is `tables[row · table_stride + j]`, the unit
// `block · (block_size / unit) + (position % block_size) / unit` (a block
// table at `unit = block_size`, the group page table at `unit = group`). A
// list not of that form (empty, longer than `list_stride`, not strictly
// ascending, a group past `t`) or a key whose unit the table does not map raises QW4_STATUS_BAD_INDEX and reads nothing.

// The exact attention core (`attention::attend`, `QwAttnParams`' arithmetic)
// of every (row, query head) over the keys its selection names, in their
// order; query head `h` reads KV head `h / (q_heads / kv_heads)`. `scores` is
// scratch of `rows · q_heads · score_stride` f32, `score_stride` at least the
// keys of every row. A row whose selection is refused is written +0.
struct Qw4AttendListParams {
  const uint16_t* q;          // [rows, q_stride], head h at h · q_head_stride
  const uint16_t* pool;       // the KV pool
  const int32_t* tables;      // [rows, table_stride]
  const int32_t* groups;      // [rows, list_stride]
  const uint32_t* counts;     // [rows]
  const uint32_t* entries;    // [rows]: the query's entry `t`
  uint16_t* out;              // [rows, out_stride], head h at h · head_dim
  float* scores;
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  uint32_t rows;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t q_stride;
  uint32_t q_head_stride;
  uint32_t out_stride;
  uint32_t table_stride;
  uint32_t list_stride;
  uint32_t group;
  uint32_t unit;
  uint32_t block_size;
  uint32_t layer;
  uint32_t layers;
  uint32_t score_stride;
  uint32_t key_off;
  float scale;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4AttendListParams, 144);
QW_ABI_FIELD(Qw4AttendListParams, rows, 72);
QW_ABI_FIELD(Qw4AttendListParams, scale, 136);

// The paged view of the same keys for FlashInfer's FA2: row `r`'s pages of
// `page_size` keys, `⌈keys / page_size⌉` of them, into
// `indices[indptr[r] ..]`. A page of the layer's K plane (V plane, a plane
// later) holding pool rows `(block · layers · 2 · block_size + offset)
// .. + page_size` from the layer's base (`layer · 2 · block_size` rows into
// block 0) is page `(block · layers · 2 · block_size + offset) / page_size`,
// where `offset` is the first key's position within its block: the target's
// page-size-`group` view of the pool and the drafter's page-size-1 view.
// `page_size` divides `group`, `unit` and `key_off`, so a page's keys are
// consecutive positions of one unit. A row whose page count is not
// `indptr[r + 1] − indptr[r]` raises QW4_STATUS_BAD_INDEX and writes nothing.
struct Qw4ListPagesParams {
  const int32_t* tables;      // [rows, table_stride]
  const int32_t* groups;      // [rows, list_stride]
  const uint32_t* counts;     // [rows]
  const uint32_t* entries;    // [rows]
  const uint32_t* indptr;     // [rows + 1]: the plan's first page of each row
  uint32_t* indices;          // the plan's page list
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  uint32_t rows;
  uint32_t table_stride;
  uint32_t list_stride;
  uint32_t group;
  uint32_t unit;
  uint32_t block_size;
  uint32_t layers;
  uint32_t key_off;
  uint32_t page_size;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4ListPagesParams, 96);
QW_ABI_FIELD(Qw4ListPagesParams, rows, 56);
QW_ABI_FIELD(Qw4ListPagesParams, reserved, 92);
