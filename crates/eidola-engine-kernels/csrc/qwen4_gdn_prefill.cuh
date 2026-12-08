// Whole-chunk DeltaNet forward ABI; the serving adapter packs ragged runs into it.
#pragma once

#include <cstddef>
#include <cstdint>

// Dense f32 inputs: q/k [sequences, tokens, 16, 128], v [sequences, tokens,
// 32, 128], beta/log_decay [sequences, tokens, 32]. Queries already include
// the attention scale. Each sequence begins at an absolute multiple of 64.
// Inputs and intermediates must be finite, keys normalized, beta in [0,1],
// and log_decay nonpositive, matching the host launch contract.
// State is [sequences, 32, 128, 128], key-major. Initial and final must differ.
// Scratch holds [sequences, tokens/64, 32] variant-specific chunk records,
// followed by any prepared operands. No parameter pointers may alias.
// Output holds BF16-rounded values widened to f32; raw_output is unrounded.
// tf32_products is 3 (hi/lo expansion) or 1 (precision experiment).
// variant: 0 baseline, 1 wide256, 2 sliced128, 3 prefetch256, 4 presplit256,
// 5 cached256, 6 compact256, 7 umma, 8 umma_cached, 9 umma_bf16,
// 10 umma_compact, 11 umma_batch, 12 umma_adaptive.
// Compact/batch use Qw4GdnPackedChunk with expanded/raw prepared operands;
// adaptive selects compact below eight sequences and batch otherwise.
// umma_bf16 requires tf32_products=1 and keeps accumulation/state f32;
// its output uses one accumulator for both terms.
// The host binds
// matching entry points. The tiled WMMA factors temporarily use w[:, :64]
// for the KK factor; UMMA factors solve the inverse in shared memory.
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

// cached256 and umma_cached append one prepared record per chunk/head after
// the entire Qw4GdnChunk array. cached256 uses the row-major arrays below;
// umma_cached stores K-major SW128 W[64,128] and decayed K[128,64] planes.
struct alignas(8) Qw4GdnSplit { float hi, lo; };
struct Qw4GdnPrepared {
  float w[2][64][128], k[2][64][128];
};
static_assert(sizeof(Qw4GdnSplit) == 8 && sizeof(Qw4GdnPrepared) == 131072);

// Packed BF16 SW128 operands stored as raw words; state remains f32.
struct Qw4GdnBf16Prepared {
  float w[1][64][64], k[1][64][64];
  float padding[64];
};
static_assert(sizeof(Qw4GdnBf16Prepared) == 33024);
// Unsplit f32 operands in K-major SW128 order; scan producers form TF32 pairs.
struct Qw4GdnRawPrepared {
  float w[1][64][128], k[1][64][128];
};
static_assert(sizeof(Qw4GdnRawPrepared) == 65536);

// Cached paths need no raw W. Inverse and entering state have disjoint stage
// lifetimes; U and delta remain separate so scan replay is idempotent.
struct Qw4GdnPackedChunk {
  float g[64], qk[64][64];
  union { float inverse[64][64]; float state[128][128]; };
  float u[64][128], delta[64][128];
};
static_assert(sizeof(Qw4GdnPackedChunk) == 147712);
