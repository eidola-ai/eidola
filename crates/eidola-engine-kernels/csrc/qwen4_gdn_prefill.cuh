// Standalone whole-chunk DeltaNet benchmark ABI. No executor uses these entries.
#pragma once

#include <cstddef>
#include <cstdint>

// Dense f32 inputs: q/k [sequences, tokens, 16, 128], v [sequences, tokens,
// 32, 128], beta/log_decay [sequences, tokens, 32]. Queries already include
// the attention scale. Each sequence begins at an absolute multiple of 64.
// State is [sequences, 32, 128, 128], key-major. Initial and final must differ.
// Scratch is [sequences, tokens/64, 32, Qw4GdnChunk]. No pointers may alias.
// Output holds BF16-rounded values widened to f32; raw_output is unrounded.
// tf32_products is 3 (hi/lo expansion) or 1 (precision experiment).
// variant: 0 baseline, 1 wide256, 2 sliced128, 3 prefetch256. The host binds
// matching entry points. Factors temporarily use w[:, :64] for the KK factor.
struct Qw4GdnPrefillParams {
  const float *q, *k, *v, *beta, *log_decay, *initial;
  float *final_state, *output, *raw_output;
  void* scratch;
  uint32_t sequences, tokens, tf32_products, variant;
};
static_assert(sizeof(Qw4GdnPrefillParams) == 96);
static_assert(alignof(Qw4GdnPrefillParams) == 8);
static_assert(offsetof(Qw4GdnPrefillParams, scratch) == 72);
static_assert(offsetof(Qw4GdnPrefillParams, sequences) == 80);
static_assert(offsetof(Qw4GdnPrefillParams, variant) == 92);

struct Qw4GdnChunk {
  float g[64];
  float inverse[64][64];
  float qk[64][64];
  float w[64][128];
  float u[64][128];
  float delta[64][128];
  float state[128][128];
};
static_assert(sizeof(Qw4GdnChunk) == 196864);
