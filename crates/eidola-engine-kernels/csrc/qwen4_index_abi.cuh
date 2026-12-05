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
