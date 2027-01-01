// Parameter structs of the Muse Glimmer 1.5 kernels: the by-value argument of
// each, mirrored field for field by `eidola-engine-cuda`'s `src/muse/abi.rs`.
// Sizes and offsets are asserted here and there; a kernel's launch-contract
// record carries `sizeof` its struct.
//
// Conventions, for every struct:
//
// - Pointers are device addresses; arrays are dense and row-major, a row's
//   stride given in elements. A BF16 array holds the 16 stored bits.
// - Rows are computed each from its own inputs alone, on a grid that is a
//   function of the row count and the widths only. A draft block's rows are
//   the exception they have to be: a row reads rows of its own block.
// - NVFP4 operands are E2M1 codes, two a byte with the low nibble first, and
//   one E4M3 scale a row and 16 columns in the layout `cutlass_nvfp4_gemm`
//   loads (512 bytes hold 128 rows by 64 columns).
// - Counts, strides and indices are the host's to check.
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen_abi.cuh"

#define MU_ABI_STRUCT(T, size) \
  static_assert(sizeof(T) == (size) && alignof(T) == 8, #T " layout is mirrored on the host")
#define MU_ABI_FIELD(T, field, offset) \
  static_assert(offsetof(T, field) == (offset), #T "::" #field " offset is mirrored on the host")

// Columns that share an NVFP4 scale.
constexpr uint32_t MU_BLOCK = 16;
// The width of an attention head.
constexpr uint32_t MU_HEAD = 128;
// Candidates the drafter keeps a position.
constexpr uint32_t MU_TOP = 16;

// The MLP input's static quantiser (`nvfp4::quantise_input`): a block's scale is
// `e4m3(gain · (amax · ⅙))`, its codes `e2m1(x · (1 / (scale · back)))`, or zeros
// under a zero scale. With `gate`, the element quantised is the SwiGLU's
// `bf16(bf16(silu(gate)) · x)`. Rows are 16-byte aligned.
struct MuQuantParams {
  const uint16_t* x;     // [rows, x_stride] BF16
  const uint16_t* gate;  // [rows, x_stride] BF16, or null
  uint8_t* codes;        // [rows, k / 2]
  uint8_t* scales;       // the GEMM's layout
  float gain;            // 1 / input_scale
  float back;            // 1 / gain
  uint32_t rows;
  uint32_t k;            // a multiple of 64
  uint32_t x_stride;
  uint32_t reserved;
};
MU_ABI_STRUCT(MuQuantParams, 56);
MU_ABI_FIELD(MuQuantParams, gain, 32);
MU_ABI_FIELD(MuQuantParams, x_stride, 48);

// The element-wise gates of an attention's output and of the drafter's MLP:
// `bf16(a · bf16(sigmoid(g)))`, or with `silu(g)`. Rows are 16-byte aligned.
struct MuGateParams {
  const uint16_t* a;  // [rows, a_stride] BF16
  const uint16_t* g;  // [rows, g_stride]
  uint16_t* out;      // [rows, out_stride]; may be a
  uint32_t rows;
  uint32_t width;     // a multiple of 8
  uint32_t a_stride;
  uint32_t g_stride;
  uint32_t out_stride;
  uint32_t silu;      // 0: sigmoid
};
MU_ABI_STRUCT(MuGateParams, 48);
MU_ABI_FIELD(MuGateParams, rows, 24);
MU_ABI_FIELD(MuGateParams, silu, 44);

// A sandwich norm's join of two layers: the output `x` normed and added to the stream,
// `h = bf16(h + norm(x · x_weight))`, and the stream normed for the layer that reads it
// next, `norm(h · h_weight)`, into `out`, or, with `codes`, quantised as `MuQuantParams`
// does. Dense rows of `n`, 16-byte aligned.
struct MuNormsParams {
  const uint16_t* x;      // [rows, n] BF16
  const float* x_weight;  // [n]
  uint16_t* h;            // [rows, n] BF16, updated
  const float* h_weight;  // [n]
  uint16_t* out;          // [rows, n] BF16, without codes; may be x
  uint8_t* codes;         // [rows, n / 2], or null
  uint8_t* scales;        // the GEMM's layout, with codes
  float x_eps;
  float h_eps;
  float gain;             // as MuQuantParams, with codes
  float back;
  uint32_t rows;
  uint32_t n;             // a multiple of 64, at most 6,656
};
MU_ABI_STRUCT(MuNormsParams, 80);
MU_ABI_FIELD(MuNormsParams, x_eps, 56);
MU_ABI_FIELD(MuNormsParams, n, 76);

// Query or key heads (`attention_rows`, the drafter's `norm_and_rotate`): per
// head, the RMS norm `bf16((x · r) · w)`, then `bf16(x · scale)` unless `scale`
// is 0, then the rotation `bf16(bf16(x · cos) + bf16(rot(x) · sin))` unless
// `cos` is null. Rows are 8-byte aligned.
struct MuHeadsParams {
  const uint16_t* x;          // [rows, x_stride]; head h at 128 h
  uint16_t* out;              // [rows, out_stride]; may be x
  const float* weight;        // [128], or null for ones
  const uint16_t* cos;        // [positions, 64] BF16, or null
  const uint16_t* sin;        // [positions, 64]
  const uint32_t* positions;  // [rows], with cos
  uint32_t rows;
  uint32_t heads;
  uint32_t x_stride;
  uint32_t out_stride;
  float eps;
  float scale;
};
MU_ABI_STRUCT(MuHeadsParams, 72);
MU_ABI_FIELD(MuHeadsParams, rows, 48);
MU_ABI_FIELD(MuHeadsParams, scale, 68);

// Attention over paged KV, the exact reference (`attention::attend`): row `r`
// sees the keys `first[r] ..= all.positions[r]`. That is a global or a sliding
// layer's own past, or, for a row of a draft block, its window of the context and
// the whole block: `all.tables` names the page of every logical block it sees.
// `all.key_first` is not read.
struct MuAttnParams {
  QwAttnParams all;
  const uint32_t* first;  // [rows]
};
MU_ABI_STRUCT(MuAttnParams, 112);
MU_ABI_FIELD(MuAttnParams, first, 104);

// The logits' multiplier and soft cap (`forward::cap_logit`), in place:
// `cap · tanh(l · multiplier / cap)`, each step rounded to BF16. Rows are
// 16-byte aligned.
struct MuCapParams {
  uint16_t* logits;  // [rows, stride] BF16
  float multiplier;
  float cap;
  uint32_t rows;
  uint32_t n;        // a multiple of 8
  uint32_t stride;
  uint32_t reserved;
};
MU_ABI_STRUCT(MuCapParams, 32);
MU_ABI_FIELD(MuCapParams, rows, 16);

// One side of the drafter's convolution (`drafter::convolve`): row `r` of a
// block takes `Σ_t (base[side][t] + coefficients) · x[r - t]` over the taps
// within its block, in tap order, rounded once.
struct MuConvParams {
  const uint16_t* x;             // [rows, width] BF16
  const uint16_t* coefficients;  // [rows, 2 · taps · groups] BF16
  const float* base;             // [2, taps, width]
  uint16_t* out;                 // [rows, width] BF16, not x
  uint32_t rows;
  uint32_t width;
  uint32_t taps;
  uint32_t groups;
  uint32_t side;
  uint32_t block;                // rows a draft block has; rows is a multiple
};
MU_ABI_STRUCT(MuConvParams, 56);
MU_ABI_FIELD(MuConvParams, rows, 32);
MU_ABI_FIELD(MuConvParams, block, 52);

// The best 16 of a row's first `n` logits (`drafter::top_k`), best first, ties
// to the lower id. Rows are 16-byte aligned.
struct MuTopParams {
  const uint16_t* logits;  // [rows, stride] BF16
  uint32_t* ids;           // [rows, 16]
  uint16_t* values;        // [rows, 16] BF16: their logits
  uint32_t rows;
  uint32_t n;              // at least 16
  uint32_t stride;
  uint32_t reserved;
};
MU_ABI_STRUCT(MuTopParams, 40);
MU_ABI_FIELD(MuTopParams, rows, 24);

// The selector's pair scores (`MuseDrafter::draft_at`): row `r`'s candidate `i`
// after predecessor `p` scores `logit_i + Σ bf16(predecessor[p] · z) ·
// successor[i]`. A block's first row follows its anchor.
struct MuScoresParams {
  const uint32_t* ids;          // [rows, 16]
  const uint16_t* values;       // [rows, 16] BF16
  const uint32_t* anchors;      // [rows / block]
  const uint16_t* z;            // [rows, rank] BF16
  const uint16_t* predecessor;  // [vocab, rank] BF16
  const uint16_t* successor;    // [vocab, rank] BF16
  float* scores;                // [rows, 16 predecessors, 16 candidates]
  uint32_t rows;
  uint32_t block;               // drafts a sequence
  uint32_t rank;
  uint32_t reserved;
};
MU_ABI_STRUCT(MuScoresParams, 72);
MU_ABI_FIELD(MuScoresParams, rows, 56);

// How one sequence chooses: `SamplingParams`, and its first draft's position.
struct MuPathSeq {
  uint64_t seed;
  uint64_t first;
  float temperature;  // 0 is greedy
  uint32_t top_k;
  float top_p;
  float min_p;
};
MU_ABI_STRUCT(MuPathSeq, 32);
MU_ABI_FIELD(MuPathSeq, min_p, 28);

// Each sequence's path through its candidates (`selector::seeded_path`).
struct MuPathParams {
  const uint32_t* ids;    // [sequences · block, 16]
  const float* scores;    // [sequences · block, 16, 16]
  const MuPathSeq* seqs;  // [sequences]
  uint32_t* drafts;       // [sequences, block]
  uint32_t sequences;
  uint32_t block;
};
MU_ABI_STRUCT(MuPathParams, 40);
MU_ABI_FIELD(MuPathParams, sequences, 32);

// The reference products on CUDA cores, in the CPU's pinned order, for checking
// the tensor cores': `nvfp4::w4a4` from stored operands, and a BF16 product whose
// sum is scaled before its one rounding (`nvfp4::w4a16` over a widened weight).
struct MuLin4Params {
  const uint8_t* x;         // [rows, k / 2]
  const uint8_t* x_scales;  // the GEMM's layout
  const uint8_t* w;         // [n, k / 2]
  const uint8_t* w_scales;  // the GEMM's layout
  uint16_t* out;            // [rows, n] BF16
  uint32_t rows;
  uint32_t n;
  uint32_t k;
  float alpha;
};
MU_ABI_STRUCT(MuLin4Params, 56);
MU_ABI_FIELD(MuLin4Params, rows, 40);

struct MuLin16Params {
  const uint16_t* x;  // [rows, k] BF16
  const uint16_t* w;  // [n, k] BF16
  uint16_t* out;      // [rows, n] BF16
  uint32_t rows;
  uint32_t n;
  uint32_t k;
  float alpha;
};
MU_ABI_STRUCT(MuLin16Params, 40);
MU_ABI_FIELD(MuLin16Params, rows, 24);
