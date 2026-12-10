// Parameter structs of the Qwen4 sparse-attention indexer's kernels, with the
// conventions of `qwen4_abi.cuh`; mirrored by `eidola-engine-cuda`'s
// `src/qwen4/abi.rs`.
//
// The indexer's region of the KV cache (X) shares the K/V pool's block ids:
// per block of `block_size` positions and per layer, the raw keys
// `[block_size, dim]` then the compressed keys `[block_size / group, dim]`,
// BF16, at `(block · layers + layer) · (block_size + block_size / group) ·
// dim`. A row's sequence maps logical block `b` (positions `b · block_size
// ..`) to `tables[row_table[row] · table_stride + b]`: a table a sequence,
// which every row of it names. A group never crosses a block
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
  const int32_t* tables;      // [tables, table_stride]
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
  const uint32_t* row_table;  // [rows]: each row's table
};
QW_ABI_STRUCT(Qw4IndexKeyParams, 112);
QW_ABI_FIELD(Qw4IndexKeyParams, rows, 64);
QW_ABI_FIELD(Qw4IndexKeyParams, eps, 100);
QW_ABI_FIELD(Qw4IndexKeyParams, row_table, 104);

// The indexer's scores: for a row at position `t`, each of its
// `n = ⌊(t + 1) / group⌋` complete groups `g` scores
// `(Σ_h relu(q_h · K_g)) / root` (`tensor::dot`'s order, the heads in the
// pinned order from +0), into `scores[row · score_stride + g]`. A group whose
// block the table does not map scores +0.
struct Qw4IndexScoreParams {
  const uint16_t* q;          // [rows, q_stride]: head h at h · dim
  const uint16_t* x;          // the X region
  const int32_t* tables;      // [tables, table_stride]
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
  uint32_t budget;            // rows whose complete groups fit it are not scored
  const uint32_t* row_table;  // [rows]: each row's table
};
QW_ABI_STRUCT(Qw4IndexScoreParams, 104);
QW_ABI_FIELD(Qw4IndexScoreParams, rows, 48);
QW_ABI_FIELD(Qw4IndexScoreParams, root, 88);
QW_ABI_FIELD(Qw4IndexScoreParams, row_table, 96);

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

// The keys a selection names (`attention_mix`'s attended positions) as pages
// of the KV pool for FlashInfer's FA2 and the exact core. For a row at entry
// `t` whose list (`Qw4IndexSelectParams`' output) holds `count` groups, key
// `i` is entry `list[i / group] · group + i % group`, for every `i` below
// `(count − 1) · group + min(group, t + 1 − list[count − 1] · group)` (each
// group whole but the last, which stops at `t`); ascending entries. Its KV
// lies at position `entry + key_off` of the row's sequence, block
// `tables[row_table[row] · table_stride + position / block_size]` of the pool
// (`QwKvWriteParams`' layout), offset `position % block_size`. A page of
// `page_size` keys is the layer's K plane rows (V plane rows, a plane later)
// `(block · layers · 2 · block_size + offset) .. + page_size` counted from the
// layer's base (`layer · 2 · block_size` rows into block 0); its index is that
// row over `page_size`: the target's page-size-`group` view of the pool and the
// drafter's page-size-1 view. `page_size` divides `group`, `block_size` and
// `key_off`, so a page's keys are consecutive positions of one block, and row
// `r`'s pages are `⌈keys / page_size⌉`, written to
// `indices[indptr[r] ..]`. A list not of that form (empty, longer than
// `list_stride`, not strictly ascending, a group past `t`), a key the table
// does not map, or a page count other than `indptr[r + 1] − indptr[r]` raises
// QW4_STATUS_BAD_INDEX and the row writes nothing.
struct Qw4ListPagesParams {
  const int32_t* groups;      // [rows, list_stride]
  const uint32_t* counts;     // [rows]
  const uint32_t* positions;  // [rows]: the query's entry `t`
  const int32_t* tables;      // [tables, table_stride]
  const uint32_t* indptr;     // [rows + 1]: the plan's first page of each row
  uint32_t* indices;          // the plan's page list
  uint32_t rows;
  uint32_t list_stride;
  uint32_t table_stride;
  uint32_t group;
  uint32_t key_off;
  uint32_t page_size;
  uint32_t block_size;
  uint32_t layers;
  uint32_t* status;           // QW4_STATUS_BAD_INDEX
  const uint32_t* row_table;  // [rows]: each row's table
};
QW_ABI_STRUCT(Qw4ListPagesParams, 96);
QW_ABI_FIELD(Qw4ListPagesParams, rows, 48);
QW_ABI_FIELD(Qw4ListPagesParams, status, 80);
QW_ABI_FIELD(Qw4ListPagesParams, row_table, 88);

// The exact attention core (`attention::attend`, `QwAttnParams`' arithmetic)
// of every (row, query head) over row `r`'s keys read in place through the
// page view: pages `indices[indptr[r] .. indptr[r + 1]]` in order, the last
// holding `last_page_len[r]` keys; key `j` of page `p` is K at
// `k_base + p · k_page_stride + j · kv_heads · head_dim` (V likewise from
// `v_base`), pool row `p · page_size + j` of either base. Query head `h` reads
// KV head `h / (q_heads / kv_heads)`. `scores` is scratch of
// `rows · q_heads · list_cap` f32. A row with no page, a last page empty or
// past `page_size`, more than `list_cap` keys, or a key at or past `pool_rows`
// raises QW4_STATUS_BAD_INDEX, reads nothing and is written +0.
struct Qw4AttendPagesParams {
  const uint16_t* q;              // [rows, q_heads · head_dim]
  uint16_t* o;                    // [rows, q_heads · head_dim]
  const uint16_t* k_base;
  const uint16_t* v_base;
  const uint32_t* indptr;         // [rows + 1]
  const uint32_t* indices;
  const uint32_t* last_page_len;  // [rows]
  float* scores;
  uint32_t* status;               // QW4_STATUS_BAD_INDEX
  uint64_t pool_rows;
  uint32_t rows;
  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t k_page_stride;         // elements
  uint32_t v_page_stride;         // elements
  uint32_t page_size;
  uint32_t list_cap;
  float scale;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4AttendPagesParams, 120);
QW_ABI_FIELD(Qw4AttendPagesParams, pool_rows, 72);
QW_ABI_FIELD(Qw4AttendPagesParams, rows, 80);
QW_ABI_FIELD(Qw4AttendPagesParams, scale, 112);
