// Parameter structs of the Qwen4 fast profile's sampler (`qwen4_sample.cuh`),
// with the conventions of `qwen4_abi.cuh`; mirrored by `eidola-engine-cuda`'s
// `src/qwen4/abi.rs`.
//
// The sampler draws each row's token from its own logit row, its parameters
// and its position: no value of the launch's shape (how many rows, which
// block, which other rows) enters its arithmetic.
#pragma once

#include <cstddef>
#include <cstdint>

// One row's sampling parameters, the serving core's `SamplingParams`: the
// layout of `eidola-engine-cuda`'s `sampler::SampleRow` (and of the shared
// sampler's `EidolaSampleRow`).
struct Qw4SampleRow {
  float temperature;   // 0: greedy
  uint32_t top_k;      // 0: off
  float top_p;         // 1: off
  float min_p;         // 0: off
  uint64_t seed;
  uint32_t position;   // the position of the token being chosen
  uint32_t logit_row;  // the row of `logits` it samples from
};
static_assert(sizeof(Qw4SampleRow) == 32, "host mirror layout");
static_assert(offsetof(Qw4SampleRow, seed) == 16, "host mirror layout");

// Status bits, the shared sampler's: a row whose logits are not finite (any
// NaN or +inf, or every one -inf in a sampled row), and a draft id at or past
// the sampleable vocabulary.
constexpr uint32_t QW4_SAMPLE_NON_FINITE = 1u;
constexpr uint32_t QW4_SAMPLE_BAD_TOKEN = 2u;

// The most ids a row's sums cover: 1,024 chunks of 256.
constexpr uint32_t QW4_SAMPLE_MAX_VOCAB = 262144u;

// `eidola_qwen4_sample`: for each row of two sets of rows (the first set's
// rows, then the second's, a block a row), the fast sampler's token
// (`eidola-engine-cuda`'s `qwen4::sampler`) into `tokens[set][row]`. A row
// whose logits are not finite raises QW4_SAMPLE_NON_FINITE and takes token 0.
struct Qw4SampleParams {
  const float* logits;             // [*, logits_stride]
  const Qw4SampleRow* rows[2];     // [num_rows[s]]
  uint32_t* tokens[2];             // [num_rows[s]]
  uint32_t* status;
  uint64_t logits_stride;          // elements
  uint32_t n;                      // the sampleable vocabulary
  uint32_t num_rows[2];
  uint32_t reserved;
};
static_assert(sizeof(Qw4SampleParams) == 72, "host mirror layout");
static_assert(offsetof(Qw4SampleParams, logits_stride) == 48, "host mirror layout");
static_assert(offsetof(Qw4SampleParams, num_rows) == 60, "host mirror layout");

// `eidola_qwen4_sample_decide`, a thread a sequence: sequence `r` has
// `num_drafts[r]` drafts at `drafts[draft_row[r] + i · draft_step]` and its
// target rows' samples at `tokens[target_row[r] + i]` (`i` in `0 ..=
// num_drafts[r]`). It keeps the drafts that equal the samples up to the first
// that does not, then that row's sample (or the bonus row's): `out[r · stride
// ..]` and their count in `counts[r]`. A draft id at or past `n` raises
// QW4_SAMPLE_BAD_TOKEN and gives a count of 0.
struct Qw4SampleDecideParams {
  const uint32_t* tokens;
  const uint32_t* target_row;  // [rows]
  const uint32_t* draft_row;   // [rows]
  const uint32_t* num_drafts;  // [rows]
  const uint32_t* drafts;
  uint32_t* out;               // [rows, stride]
  uint32_t* counts;            // [rows]
  uint32_t* status;
  uint32_t n;
  uint32_t draft_step;
  uint32_t stride;
  uint32_t rows;
};
static_assert(sizeof(Qw4SampleDecideParams) == 80, "host mirror layout");
static_assert(offsetof(Qw4SampleDecideParams, n) == 64, "host mirror layout");
