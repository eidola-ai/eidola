// The Qwen4 fast profile's DeltaNet recurrence in chunks: one source for the
// device (`qwen4_dn_chunk.cu`) and for the host check (`eidola-engine-cuda`'s
// `oracle/qwen4_launch_host.cc`).
//
// Per value head the state `S` is `d_k × d_v` (128 × v_dim) and, for position
// t with gates `β_t` and log decay `g_t` (`α_t = exp(g_t)`),
//
//   S ← α_t S;   δ_t = β_t (v_t − Sᵀk_t);   S ← S + k_t δ_tᵀ;   o_t = Sᵀq_t.
//
// Positions are taken a chunk of `kChunk` at a time: chunk `m` of a run is its
// positions `16m .. 16m + 16`, and a run starts at a chunk boundary of its
// sequence, so chunks are fixed ranges of positions. Within a chunk from the
// state `S₀` before it, with `G_t = Σ_{s ≤ t} g_s` over the chunk's positions
// (from +0, ascending) and `γ_t = exp(G_t)`:
//
//   A_ts = β_t (k_t·k_s) exp(G_t − G_s)       s < t
//   W_t  = β_t γ_t k_t − Σ_{s<t} A_ts W_s     U_t = β_t v_t − Σ_{s<t} A_ts U_s
//   δ    = U − W S₀
//   o_t  = (γ_t q_t)ᵀ S₀ + Σ_{s ≤ t} exp(G_t − G_s)(q_t·k_s) δ_s
//   S'   = γ_15 S₀ + Σ_s exp(G_15 − G_s) k_s δ_sᵀ    (the state after the chunk)
//
// which is the recurrence in exact arithmetic (the gated delta rule's WY
// form). Every exponent is at most 0.
//
// A block computes 32 value columns of one (run, value head), its slice of
// the state in shared memory across the run's chunks. Row `r` of every
// chunk-sized array is the chunk's position `r`, and what row `r` holds is a
// function of the chunk's state and of rows `0 .. r` alone: the dots and the
// substitution read rows at or before their own, a tensor-core product's row
// is its own row's sums, and the outputs' sums stop at their own row. So a
// position's output is the same bits whichever later positions its launch
// holds (none past a run's end: those rows are zeros), and a chunk's state is
// computed only once all its positions are present. Every value is a function
// of the run's source state and its positions' inputs, in one fixed order, so
// of the sequence's positions alone: whatever else the launch holds, wherever
// the run's positions lie in the staged arrays, and however a sequence is split
// between launches, each resuming from the state at the chunk boundary before
// its first new position.
//
// The products `W S₀`, `(γ q) S₀` and `K̂ᵀ δ` run on the tensor cores as three
// TF32 products of a split of each operand into its TF32 rounding and the
// TF32 rounding of the rest (`lo·hi`, `hi·lo`, then `hi·hi`, accumulated in
// f32 in that order a step of 8 at a time, ascending); the rest is f32, each
// product fused into the sum it joins where written so. The host computes a
// product's step as the exact sum of its eight products and the accumulator,
// rounded once: the device's tensor cores need not round so, and the host
// check holds the body's structure, not the device's bits.
#pragma once

#include "qwen4_ops.cuh"

#if !defined(__CUDA_ARCH__)
#include <cmath>
#include <cstring>
#endif

namespace q4k {

constexpr uint32_t kChunk = QW4_DN_CHUNK;
constexpr uint32_t kChunkKey = qwk::kKeyDim;
// Value columns a block computes, threads a block, and its warps.
constexpr uint32_t kChunkCols = 32;
constexpr uint32_t kChunkThreads = 128;
constexpr uint32_t kChunkWarps = kChunkThreads / 32;
// Row strides, padded so that a warp's tensor-core operand loads fall in
// distinct banks: queries and `W` (an A operand by rows), keys (`K̂`, an A
// operand by columns), the state and `δ` (B operands).
constexpr uint32_t kChunkQs = kChunkKey + 4;
constexpr uint32_t kChunkKs = kChunkKey + 8;
constexpr uint32_t kChunkSs = kChunkCols + 8;
static_assert(kChunk == 16 && kChunkKey == 128, "the tiles' shapes");
static_assert(kChunkWarps * 8 == kChunkCols, "a warp an 8-column tile of the outputs");

// What a body computes: the recurrence (`kChunkForm`), its products as one
// TF32 product each (`kChunkTf32`, a measurement), or, for the host check's
// teeth, a body that is wrong in one way (`kChunkTooth*`); each with its outputs
// rounded to BF16, or with `kChunkRaw` not.
constexpr uint32_t kChunkForm = 0;
constexpr uint32_t kChunkTf32 = 1;
// The substitution without its last term.
constexpr uint32_t kChunkToothSubst = 2;
// `exp(G_s − G_t)` in place of `exp(G_t − G_s)`.
constexpr uint32_t kChunkToothDecay = 3;
// `G` summed from the run's start, not each chunk's.
constexpr uint32_t kChunkToothCarry = 4;
// The outputs' sums over every row, the later ones' terms multiplied by 0.
constexpr uint32_t kChunkToothMask = 5;
// The dots' lanes combined in an order that depends on the chunk's row count.
constexpr uint32_t kChunkToothWidth = 6;
// With any of the above: each output stored as its f32 value, unrounded, for the
// tests' bitwise comparisons (a BF16 rounding hides most differences of an ulp).
constexpr uint32_t kChunkRaw = 0x100;

// The variant's arithmetic, without `kChunkRaw`.
DS_FN constexpr uint32_t chunk_form(uint32_t variant) { return variant & 0xffu; }

struct QW_ALIGN16 ChunkShared {
  float s[kChunkKey][kChunkSs];   // the slice of the state before the chunk
  float k[kChunk][kChunkKs];      // keys, then the decayed keys `K̂`
  float q[kChunk][kChunkQs];      // queries, then `γ_t q_t`
  float w[kChunk][kChunkQs];      // `W`
  float v[kChunk][kChunkCols];    // the slice's values
  float u[kChunk][kChunkCols];    // `U`
  float d[kChunk][kChunkSs];      // `δ`
  float pq[kChunk][kChunkCols];   // `(γ q) S₀`
  float a[kChunk][kChunk];        // `A_ts`, s < t
  float qk[kChunk][kChunk];       // `exp(G_t − G_s)(q_t·k_s)`, s ≤ t
  float beta[kChunk];
  float g[kChunk];
  float bg[kChunk];   // `β_t γ_t`
  float gam[kChunk];  // `γ_t`
  float dec[kChunk];  // `exp(G_15 − G_t)`
  float carry;        // (`kChunkToothCarry`) `G` before the chunk
};

// `a · b + c` rounded once.
DS_FN float chunk_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

// `x` rounded to TF32 (10 fraction bits), to nearest with ties away from zero
// (`cvt.rna.tf32.f32`), as an f32.
DS_FN float tf32_round(float x) {
#if defined(__CUDA_ARCH__)
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return __uint_as_float(r);
#else
  uint32_t b;
  std::memcpy(&b, &x, 4);
  if ((b & 0x7f800000u) != 0x7f800000u) b = (b + 0x1000u) & 0xffffe000u;
  float r;
  std::memcpy(&r, &b, 4);
  return r;
#endif
}

// The split of `x`: its TF32 rounding and the TF32 rounding of the rest.
DS_FN void tf32_split(float x, float& hi, float& lo) {
  hi = tf32_round(x);
  lo = tf32_round(x - hi);
}

// Positions `(r, s)` of dot `dot`: dots `0 .. 136` the queries' (`s ≤ r`), row
// by row, then `136 .. 256` the keys' (`s < r`).
DS_FN void chunk_dot(uint32_t dot, bool& keys, uint32_t& r, uint32_t& s) {
  keys = dot >= kChunk * (kChunk + 1) / 2;
  uint32_t x = keys ? dot - kChunk * (kChunk + 1) / 2 : dot;
  r = keys ? 1 : 0;
  // Row `r` holds `r + 1` query dots, `r` key dots.
  while (x >= (keys ? r : r + 1)) {
    x -= keys ? r : r + 1;
    ++r;
  }
  s = x;
}

// `Σ_i x_i y_i` over a row: lane `e` takes `i ≡ e (mod 4)` from +0 in ascending
// `i`, each product fused; then `(l0 + l1) + (l2 + l3)`.
template <uint32_t kVariant>
DS_FN float chunk_dot(const float* x, const float* y, uint32_t n) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  QW_UNROLL
  for (uint32_t i = 0; i < kChunkKey; i += 4) {
    float xv[4];
    float yv[4];
    qwk::dn_load4(x + i, xv);
    qwk::dn_load4(y + i, yv);
    QW_UNROLL
    for (uint32_t e = 0; e < 4; ++e) acc[e] = chunk_fma(xv[e], yv[e], acc[e]);
  }
  if (chunk_form(kVariant) == kChunkToothWidth && n < kChunk) return (acc[0] + acc[2]) + (acc[1] + acc[3]);
  return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

// ---- the products ----

#if defined(__CUDA_ARCH__)
// `c += a·b` on the tensor cores (m16n8k8, TF32 operands, f32 accumulate).
__device__ __forceinline__ void chunk_mma(float c[4], const float a[4], const float b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])), "r"(__float_as_uint(a[2])),
        "r"(__float_as_uint(a[3])), "r"(__float_as_uint(b[0])), "r"(__float_as_uint(b[1])));
}

// One step of 8 of a product from split operands: `lo·hi`, `hi·lo`, `hi·hi`
// (`kChunkTf32`: `hi·hi` alone).
template <uint32_t kVariant>
__device__ __forceinline__ void chunk_step(float c[4], const float ah[4], const float al[4],
                                           const float bh[2], const float bl[2]) {
  if (chunk_form(kVariant) != kChunkTf32) {
    chunk_mma(c, al, bh);
    chunk_mma(c, ah, bl);
  }
  chunk_mma(c, ah, bh);
}

__device__ __forceinline__ void split4(const float x[4], float hi[4], float lo[4]) {
  QW_UNROLL
  for (uint32_t e = 0; e < 4; ++e) tf32_split(x[e], hi[e], lo[e]);
}

__device__ __forceinline__ void split2(const float x[2], float hi[2], float lo[2]) {
  tf32_split(x[0], hi[0], lo[0]);
  tf32_split(x[1], hi[1], lo[1]);
}
#else
// The host's step of 8 of one output: `c` plus the eight products, summed
// exactly and rounded once.
DS_FN float chunk_step8(float c, const float* a, uint32_t as, const float* b, uint32_t bs) {
  double sum = static_cast<double>(c);
  for (uint32_t k = 0; k < 8; ++k) {
    sum += static_cast<double>(a[k * as]) * static_cast<double>(b[k * bs]);
  }
  return static_cast<float>(sum);
}

// One output's product over `steps` steps of 8 from `c`: `a` its row (`as`
// apart), `b` its column (`bs` apart), each split as the device splits them.
template <uint32_t kVariant>
DS_FN float chunk_dot_tc(float c, const float* a, uint32_t as, const float* b, uint32_t bs,
                         uint32_t steps) {
  for (uint32_t ks = 0; ks < steps; ++ks) {
    float ah[8], al[8], bh[8], bl[8];
    for (uint32_t k = 0; k < 8; ++k) {
      tf32_split(a[(8 * ks + k) * as], ah[k], al[k]);
      tf32_split(b[(8 * ks + k) * bs], bh[k], bl[k]);
    }
    if (chunk_form(kVariant) != kChunkTf32) {
      c = chunk_step8(c, al, 1, bh, 1);
      c = chunk_step8(c, ah, 1, bl, 1);
    }
    c = chunk_step8(c, ah, 1, bh, 1);
  }
  return c;
}
#endif

// Thread `t`'s share of `W S₀` and `(γ q) S₀`: warp `w` the outputs' columns
// `8w .. 8w + 8`, its lane the m16n8 accumulator's four values; `δ = U − W S₀`
// and `(γ q) S₀` into the shared arrays.
template <uint32_t kVariant>
DS_FN void chunk_products(ChunkShared& sh, uint32_t t) {
  const uint32_t lane = t % 32;
  const uint32_t n0 = 8 * (t / 32);
  const uint32_t g = lane / 4;
  const uint32_t tq = lane % 4;
  float cw[4];
  float cq[4];
#if defined(__CUDA_ARCH__)
  QW_UNROLL
  for (uint32_t e = 0; e < 4; ++e) cw[e] = cq[e] = 0.0f;
  QW_UNROLL
  for (uint32_t ks = 0; ks < kChunkKey / 8; ++ks) {
    const uint32_t k0 = 8 * ks;
    const float b[2] = {sh.s[k0 + tq][n0 + g], sh.s[k0 + tq + 4][n0 + g]};
    const float aw[4] = {sh.w[g][k0 + tq], sh.w[g + 8][k0 + tq], sh.w[g][k0 + tq + 4],
                         sh.w[g + 8][k0 + tq + 4]};
    const float aq[4] = {sh.q[g][k0 + tq], sh.q[g + 8][k0 + tq], sh.q[g][k0 + tq + 4],
                         sh.q[g + 8][k0 + tq + 4]};
    float bh[2], bl[2], ah[4], al[4];
    split2(b, bh, bl);
    split4(aw, ah, al);
    chunk_step<kVariant>(cw, ah, al, bh, bl);
    split4(aq, ah, al);
    chunk_step<kVariant>(cq, ah, al, bh, bl);
  }
#else
  for (uint32_t e = 0; e < 4; ++e) {
    const uint32_t r = g + 8 * (e / 2);
    const uint32_t c = n0 + 2 * tq + e % 2;
    cw[e] = chunk_dot_tc<kVariant>(0.0f, sh.w[r], 1, &sh.s[0][c], kChunkSs, kChunkKey / 8);
    cq[e] = chunk_dot_tc<kVariant>(0.0f, sh.q[r], 1, &sh.s[0][c], kChunkSs, kChunkKey / 8);
  }
#endif
  QW_UNROLL
  for (uint32_t e = 0; e < 4; ++e) {
    const uint32_t r = g + 8 * (e / 2);
    const uint32_t c = n0 + 2 * tq + e % 2;
    sh.d[r][c] = sh.u[r][c] - cw[e];
    sh.pq[r][c] = cq[e];
  }
}

// Thread `t`'s share of the state after a whole chunk,
// `γ_15 S₀ + K̂ᵀ δ`: warp `w` the state's rows `32w .. 32w + 32` (two m16
// tiles) and all four n8 tiles of its columns, its lane each accumulator's
// four values, written over the values of `S₀` it read.
template <uint32_t kVariant>
DS_FN void chunk_update(ChunkShared& sh, uint32_t t) {
  const uint32_t lane = t % 32;
  const uint32_t m0 = 32 * (t / 32);
  const uint32_t g = lane / 4;
  const uint32_t tq = lane % 4;
  const float gam = sh.gam[kChunk - 1];
  float c[2][4][4];
  QW_UNROLL
  for (uint32_t mt = 0; mt < 2; ++mt) {
    QW_UNROLL
    for (uint32_t nt = 0; nt < 4; ++nt) {
      QW_UNROLL
      for (uint32_t e = 0; e < 4; ++e) {
        c[mt][nt][e] = gam * sh.s[m0 + 16 * mt + g + 8 * (e / 2)][8 * nt + 2 * tq + e % 2];
      }
    }
  }
#if defined(__CUDA_ARCH__)
  QW_UNROLL
  for (uint32_t ks = 0; ks < kChunk / 8; ++ks) {
    const uint32_t k0 = 8 * ks;
    float bh[4][2], bl[4][2];
    QW_UNROLL
    for (uint32_t nt = 0; nt < 4; ++nt) {
      const float b[2] = {sh.d[k0 + tq][8 * nt + g], sh.d[k0 + tq + 4][8 * nt + g]};
      split2(b, bh[nt], bl[nt]);
    }
    QW_UNROLL
    for (uint32_t mt = 0; mt < 2; ++mt) {
      const uint32_t i = m0 + 16 * mt + g;
      const float a[4] = {sh.k[k0 + tq][i], sh.k[k0 + tq][i + 8], sh.k[k0 + tq + 4][i],
                          sh.k[k0 + tq + 4][i + 8]};
      float ah[4], al[4];
      split4(a, ah, al);
      QW_UNROLL
      for (uint32_t nt = 0; nt < 4; ++nt) chunk_step<kVariant>(c[mt][nt], ah, al, bh[nt], bl[nt]);
    }
  }
#else
  for (uint32_t mt = 0; mt < 2; ++mt) {
    for (uint32_t nt = 0; nt < 4; ++nt) {
      for (uint32_t e = 0; e < 4; ++e) {
        const uint32_t i = m0 + 16 * mt + g + 8 * (e / 2);
        const uint32_t j = 8 * nt + 2 * tq + e % 2;
        c[mt][nt][e] =
            chunk_dot_tc<kVariant>(c[mt][nt][e], &sh.k[0][i], kChunkKs, &sh.d[0][j], kChunkSs,
                                   kChunk / 8);
      }
    }
  }
#endif
  QW_UNROLL
  for (uint32_t mt = 0; mt < 2; ++mt) {
    QW_UNROLL
    for (uint32_t nt = 0; nt < 4; ++nt) {
      QW_UNROLL
      for (uint32_t e = 0; e < 4; ++e) {
        sh.s[m0 + 16 * mt + g + 8 * (e / 2)][8 * nt + 2 * tq + e % 2] = c[mt][nt][e];
      }
    }
  }
}

// ---- the block ----

// Whether `after` names a state the run holds: a chunk boundary within it.
DS_FN bool chunk_write_ok(const QwDnSeq& s, uint32_t after) {
  return after % kChunk == 0 && after <= s.count;
}

// The block's slice of the state to the image at `dst`, columns past `v_dim`
// left unwritten.
DS_FN void chunk_store(const QwDnRecParams& p, uint64_t dst, uint32_t h, uint32_t slice,
                       uint32_t t, const ChunkShared& sh) {
  float* out = qwk::dn_state_at(dst, p.state_offset);
  for (uint32_t m = 0; m < kChunkKey * kChunkCols / kChunkThreads; ++m) {
    const uint32_t x = t + m * kChunkThreads;
    const uint32_t i = x / kChunkCols;
    const uint32_t jj = x % kChunkCols;
    const uint32_t j = slice * kChunkCols + jj;
    if (j < p.v_dim) out[qwk::dn_state_index(h, i, j, p.v_dim)] = sh.s[i][jj];
  }
}

// The stores due once `done` positions of the run are folded.
template <class P>
DS_DEV void chunk_stores(const QwDnRecParams& p, const QwDnSeq& s, uint32_t done, uint32_t h,
                         uint32_t slice, const P& par, ChunkShared& sh) {
  bool any = false;
  for (uint32_t w = 0; w < s.writes && w < 4; ++w) {
    any |= s.write_after[w] == done && chunk_write_ok(s, done);
  }
  if (!any) return;
  par.run([&](uint32_t t) {
    for (uint32_t w = 0; w < s.writes && w < 4; ++w) {
      if (s.write_after[w] == done) chunk_store(p, s.write_dst[w], h, slice, t, sh);
    }
  });
}

// Block (`bx`, value head `h`): run `bx / slices`, value columns
// `32 · (bx % slices) ..` of head `h`.
template <uint32_t kVariant, class P>
DS_DEV void dn_chunk_block(const Qw4DnChunkParams& cp, uint32_t bx, uint32_t h, const P& par,
                           ChunkShared& sh) {
  const QwDnRecParams& p = cp.rec;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = bx % slices;
  const QwDnSeq s = p.seqs[bx / slices];
  const uint32_t kh = h / (p.v_heads / p.k_heads);
  // The source state, and the refusal of what the run cannot hold.
  par.run([&](uint32_t t) {
    const float* src = s.src == 0 ? nullptr : qwk::dn_state_at(s.src, p.state_offset);
    for (uint32_t m = 0; m < kChunkKey * kChunkCols / kChunkThreads; ++m) {
      const uint32_t x = t + m * kChunkThreads;
      const uint32_t i = x / kChunkCols;
      const uint32_t jj = x % kChunkCols;
      const uint32_t j = slice * kChunkCols + jj;
      sh.s[i][jj] =
          src != nullptr && j < p.v_dim ? src[qwk::dn_state_index(h, i, j, p.v_dim)] : 0.0f;
    }
    if (t == 0) {
      bool bad = s.live != 0 || s.writes > 4;
      for (uint32_t w = 0; w < s.writes && w < 4; ++w) bad |= !chunk_write_ok(s, s.write_after[w]);
      if (bad && bx % slices == 0 && h == 0) ds::status_or(cp.status, QW_STATUS_BAD_INDEX);
      sh.carry = 0.0f;
    }
  });
  chunk_stores(p, s, 0, h, slice, par, sh);
  for (uint32_t c0 = 0; c0 < s.count; c0 += kChunk) {
    const uint32_t n = s.count - c0 < kChunk ? s.count - c0 : kChunk;
    bool update = n == kChunk && c0 + kChunk < s.count;
    for (uint32_t w = 0; w < s.writes && w < 4; ++w) update |= s.write_after[w] == c0 + kChunk;
    update &= n == kChunk;
    // The chunk's inputs, zeros past the run's positions or `v_dim`.
    par.run([&](uint32_t t) {
      for (uint32_t m = 0; m < kChunk * kChunkKey / 4 / kChunkThreads; ++m) {
        const uint32_t x = t + m * kChunkThreads;
        const uint32_t r = x / (kChunkKey / 4);
        const uint32_t i = 4 * (x % (kChunkKey / 4));
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (r < n) {
          const uint64_t at =
              (static_cast<uint64_t>(s.first + c0 + r) * p.k_heads + kh) * kChunkKey + i;
          qwk::dn_load4(p.k + at, kv);
          qwk::dn_load4(p.q + at, qv);
        }
        QW_UNROLL
        for (uint32_t e = 0; e < 4; ++e) {
          sh.k[r][i + e] = kv[e];
          sh.q[r][i + e] = qv[e];
        }
      }
      for (uint32_t m = 0; m < kChunk * kChunkCols / kChunkThreads; ++m) {
        const uint32_t x = t + m * kChunkThreads;
        const uint32_t r = x / kChunkCols;
        const uint32_t jj = x % kChunkCols;
        const uint32_t j = slice * kChunkCols + jj;
        sh.v[r][jj] =
            r < n && j < p.v_dim
                ? p.v[(static_cast<uint64_t>(s.first + c0 + r) * p.v_heads + h) * p.v_dim + j]
                : 0.0f;
      }
      if (t < kChunk) {
        const uint64_t vh = static_cast<uint64_t>(s.first + c0 + t) * p.v_heads + h;
        sh.beta[t] = t < n ? p.beta[vh] : 0.0f;
        sh.g[t] = t < n ? cp.g[vh] : 0.0f;
      }
    });
    // The dots, their decays, and each row's factors.
    par.run([&](uint32_t t) {
      float G[kChunk];
      float acc = chunk_form(kVariant) == kChunkToothCarry ? sh.carry : 0.0f;
      QW_UNROLL
      for (uint32_t r = 0; r < kChunk; ++r) {
        acc = acc + sh.g[r];
        G[r] = acc;
      }
      for (uint32_t dot = t; dot < kChunk * kChunk; dot += kChunkThreads) {
        bool keys;
        uint32_t r, c;
        chunk_dot(dot, keys, r, c);
        const float e = chunk_form(kVariant) == kChunkToothDecay ? ds::exp32(G[c] - G[r])
                                                     : ds::exp32(G[r] - G[c]);
        if (keys) {
          sh.a[r][c] = (sh.beta[r] * chunk_dot<kVariant>(sh.k[r], sh.k[c], n)) * e;
        } else {
          sh.qk[r][c] = chunk_dot<kVariant>(sh.q[r], sh.k[c], n) * e;
        }
      }
      if (t < kChunk) {
        const float gam = ds::exp32(G[t]);
        sh.gam[t] = gam;
        sh.bg[t] = sh.beta[t] * gam;
        sh.dec[t] = ds::exp32(G[kChunk - 1] - G[t]);
      }
    });
    // `W` and `U` by forward substitution, a column a thread, and `γ_t q_t`.
    par.run([&](uint32_t t) {
      for (uint32_t r = 0; r < kChunk; ++r) {
        const uint32_t terms = chunk_form(kVariant) == kChunkToothSubst && r > 0 ? r - 1 : r;
        float x = sh.bg[r] * sh.k[r][t];
        for (uint32_t c = 0; c < terms; ++c) x = chunk_fma(-sh.a[r][c], sh.w[c][t], x);
        sh.w[r][t] = x;
        sh.q[r][t] = sh.q[r][t] * sh.gam[r];
      }
      if (t < kChunkCols) {
        for (uint32_t r = 0; r < kChunk; ++r) {
          const uint32_t terms = chunk_form(kVariant) == kChunkToothSubst && r > 0 ? r - 1 : r;
          float x = sh.beta[r] * sh.v[r][t];
          for (uint32_t c = 0; c < terms; ++c) x = chunk_fma(-sh.a[r][c], sh.u[c][t], x);
          sh.u[r][t] = x;
        }
      }
      if (t == 0 && chunk_form(kVariant) == kChunkToothCarry) {
        float g = sh.carry;
        for (uint32_t r = 0; r < kChunk; ++r) g = g + sh.g[r];
        sh.carry = g;
      }
    });
    par.run([&](uint32_t t) { chunk_products<kVariant>(sh, t); });
    // The outputs; and before an update, the decayed keys.
    par.run([&](uint32_t t) {
      const uint32_t jj = t % kChunkCols;
      const uint32_t j = slice * kChunkCols + jj;
      for (uint32_t r = t / kChunkCols; r < n; r += kChunkThreads / kChunkCols) {
        if (c0 + r < s.out_from || j >= p.v_dim) continue;
        float acc = 0.0f;
        if (chunk_form(kVariant) == kChunkToothMask) {
          for (uint32_t c = 0; c < kChunk; ++c) {
            acc = chunk_fma(c <= r ? sh.qk[r][c] : 0.0f, sh.d[c][jj], acc);
          }
        } else {
          for (uint32_t c = 0; c <= r; ++c) acc = chunk_fma(sh.qk[r][c], sh.d[c][jj], acc);
        }
        const float o = sh.pq[r][jj] + acc;
        if ((kVariant & kChunkRaw) != 0) {
          p.out[(static_cast<uint64_t>(s.first + c0 + r) * p.v_heads + h) * p.v_dim + j] = o;
        } else {
          qwk::dn_rec_out(p, s.first + c0 + r, h, j, o);
        }
      }
      if (update) {
        for (uint32_t r = 0; r < kChunk; ++r) sh.k[r][t] = sh.k[r][t] * sh.dec[r];
      }
    });
    if (!update) continue;
    par.run([&](uint32_t t) { chunk_update<kVariant>(sh, t); });
    chunk_stores(p, s, c0 + kChunk, h, slice, par, sh);
  }
}

}  // namespace q4k
