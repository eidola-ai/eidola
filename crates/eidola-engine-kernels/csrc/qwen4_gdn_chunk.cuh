// The Qwen4 fast profile's chunked Gated DeltaNet forward for prompt spans:
// one source for the device (`qwen4_gdn_chunk.cu`) and for the host check
// (`eidola-engine-cuda`'s `oracle/qwen4_launch_host.cc`).
//
// A piece is a run of a sequence's positions that starts on the 64-position
// grid of its span, described by the recurrence's own `QwDnSeq`: positions
// `first .. first + count` of `dn_in`'s arrays, read where `dn_in` wrote them,
// from the state at `src` (null: zero). Its chunks are positions
// `64c .. 64c + 64`; the last may be partial. A block owns one piece, one value
// head and `kNv` of its 128 value columns, and carries that slice of the state
// across the piece's chunks in tensor memory. Per chunk, with `G` the running
// sum of `log α` from the chunk's first position, `γ = exp(G)`:
//
//   A[t][s] = β_t (k_t · k_s) exp(G_t − G_s)          s < t, f32
//   T       = (I + A)⁻¹                               f32, blocked by 16
//   W = T (βγK),  U = T (βV)                          BF16 operands
//   D = U − W S                                       f32, then BF16
//   O = (γQ) S + L D,  L[t][s] = (q_t · k_s) exp(G_t − G_s), s ≤ t
//   S ← γ_last S + (exp(G_last − G) K)ᵀ D             f32 accumulator
//
// Every product is a tcgen05 MMA (kind::f16, BF16 operands, f32 accumulator,
// K steps of 16 in ascending order); its operands are rounded to BF16 (to
// nearest even) from f32 when staged. The state, the gates, the inverse, D's
// subtraction and every accumulator stay f32. A padded row of a partial chunk
// has zero key, query, value and write strength and a decay of 1, so it adds
// exact zeros and leaves `G` at the last real row's.
//
// A position's bits are a function of its piece's rows up to it and the state
// the piece starts from: no block reads another piece's rows or state, and a
// piece cut at a grid point and continued from the state stored there computes
// what the uncut piece does. The value slice width chooses only how many
// blocks share a head.
//
// The body is a sequence of phases (`Par::run`), as `ds_body.cuh`'s are: on the
// device every thread runs each phase for its own index and meets a barrier;
// on the host every index runs in turn, descending, over garbage shared memory.
// Tensor-memory reads and writes, the MMAs, their commits and waits, and the
// fences are the `Tc` device's: tcgen05 on the GPU, an emulation over a
// 128-lane, 512-column array on the host, which rounds each 16-deep step's
// exact sum to f32 (`eidola-engine-cuda`'s reference does the same). A thread's
// next chunk inputs, loaded ahead into registers on the device, live in
// `Fetch`, one per thread on the host.
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen_abi.cuh"

#if defined(__CUDACC__)
#define GC_FN __device__ __forceinline__
#define GC_UNROLL _Pragma("unroll")
#else
#include <cmath>
#include <cstring>
#define GC_FN inline
#define GC_UNROLL
#endif

// One launch over `piece_count` pieces of one DeltaNet layer: grid
// `(piece_count · 128 / kNv, 32)`, one block of 256 threads per piece, value
// column slice and value head. Queries, keys, values, write strengths and
// decays are `dn_in`'s arrays (`QwDnPrepParams`), the queries scaled and both
// L2-normalised, `alpha = exp(g)`. `out` takes each position's output at or
// past its piece's `out_from` (rounded to BF16, as f32), as the recurrence's.
// A piece's `live_after` and `write_after` must each be 0, a multiple of 64
// below `count`, `count`, or (live) `count + 1` for never. The state of a layer
// is `[32][128][128]` f32, key major, at the address given plus `state_offset`.
// `clocks` is null, or takes per block `kGdnClockSlots` sums of cycles, one per
// part of the chunk loop (`Clock`), for the bench.
struct Qw4GdnChunkParams {
  const QwDnSeq* pieces;
  const float* q;      // [positions, 16 · 128]
  const float* k;      // [positions, 16 · 128]
  const float* v;      // [positions, 32 · 128]
  const float* beta;   // [positions, 32]
  const float* alpha;  // [positions, 32]
  float* out;          // [positions, 32 · 128]
  uint64_t state_offset;
  uint64_t* clocks;
  uint32_t piece_count;
  uint32_t reserved[3];
};
static_assert(sizeof(Qw4GdnChunkParams) == 88, "Qw4GdnChunkParams");
static_assert(offsetof(Qw4GdnChunkParams, state_offset) == 56, "state_offset");
static_assert(offsetof(Qw4GdnChunkParams, clocks) == 64, "clocks");
static_assert(offsetof(Qw4GdnChunkParams, piece_count) == 72, "piece_count");

constexpr uint32_t kGdnClockSlots = 16;

namespace gdnc {

constexpr uint32_t kC = 64;      // positions a chunk
constexpr uint32_t kD = 128;     // key and value head width
constexpr uint32_t kKeyHeads = 16;
constexpr uint32_t kValueHeads = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kAStride = 65;  // the f32 matrix the inverse reads, padded

// The parts of a chunk the bench's clocks sum.
enum Clock : uint32_t {
  kClockStage = 0,    // gates, keys and queries, the state's operand
  kClockFactors = 1,  // K Kᵀ and Q Kᵀ
  kClockMasks = 2,    // A and L
  kClockInverse = 3,  // T
  kClockWu = 4,       // W and U, the other operands, the next chunk's loads
  kClockWs = 5,       // W's operand, W S
  kClockDelta = 6,    // D, the state's decay
  kClockUpdate = 7,   // O and the state's update
  kClockStore = 8,    // outputs and state stores
  kClockEdges = 9,    // the first state's load, allocation, release
};

GC_FN uint32_t f32_bits(float x) {
#if defined(__CUDACC__)
  return __float_as_uint(x);
#else
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
#endif
}

GC_FN float bits_f32(uint32_t b) {
#if defined(__CUDACC__)
  return __uint_as_float(b);
#else
  float x;
  std::memcpy(&x, &b, 4);
  return x;
#endif
}

// BF16 to nearest even of a finite f32: its 16 bits.
GC_FN uint32_t bf16_bits(float x) {
  const uint32_t b = f32_bits(x);
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

GC_FN float bf16_value(uint32_t h) { return bits_f32(h << 16); }

GC_FN float bf16_round(float x) { return bf16_value(bf16_bits(x)); }

GC_FN float floor_f32(float x) {
#if defined(__CUDACC__)
  return floorf(x);
#else
  return std::floor(x);
#endif
}

// e^x in f32 from `+ − ×` alone, the same bits on the device, on a host and in
// `eidola-engine-cuda`'s reference: `n = ⌊x log₂e + ½⌋`, `r = (x − n ln2_hi) −
// n ln2_lo`, `e^r` by its degree-7 Taylor polynomial, scaled by `2ⁿ`. Below
// −87 it is 0; above 88, 2¹²⁷.
GC_FN float gate_exp(float x) {
  if (!(x > -87.0f)) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  const float n = floor_f32(x * bits_f32(0x3fb8aa3bu) + 0.5f);
  const float r = (x - n * bits_f32(0x3f317200u)) - n * bits_f32(0x35bfbe8eu);
  float p = bits_f32(0x39500d01u);         // 1/5040
  p = p * r + bits_f32(0x3ab60b61u);       // 1/720
  p = p * r + bits_f32(0x3c088889u);       // 1/120
  p = p * r + bits_f32(0x3d2aaaabu);       // 1/24
  p = p * r + bits_f32(0x3e2aaaabu);       // 1/6
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t e = static_cast<int32_t>(n);
  if (e < -126) return p * bits_f32(uint32_t(e + 126 + 127) << 23) * bits_f32(0x00800000u);
  return p * bits_f32(uint32_t(e + 127) << 23);
}

// ln x in f32 of a positive normal `x`, likewise: `x = m 2ᵉ` with `m` in
// `(√½, √2]`, `s = (m − 1)/(m + 1)`, `ln m = 2s(1 + s²/3 + … + s¹⁰/11)`,
// `ln x = e ln2_hi + (ln m + e ln2_lo)`.
GC_FN float gate_log(float x) {
  const uint32_t b = f32_bits(x);
  int32_t e = static_cast<int32_t>((b >> 23) & 0xffu) - 127;
  float m = bits_f32((b & 0x007fffffu) | 0x3f800000u);
  if (m > bits_f32(0x3fb504f3u)) {
    m = m * 0.5f;
    e += 1;
  }
  const float ef = static_cast<float>(e);
  const float s = (m - 1.0f) / (m + 1.0f);
  const float z = s * s;
  float p = bits_f32(0x3dba2e8cu);    // 1/11
  p = p * z + bits_f32(0x3de38e39u);  // 1/9
  p = p * z + bits_f32(0x3e124925u);  // 1/7
  p = p * z + bits_f32(0x3e4ccccdu);  // 1/5
  p = p * z + bits_f32(0x3eaaaaabu);  // 1/3
  p = p * z + 1.0f;
  return ef * bits_f32(0x3f317200u) + ((2.0f * s) * p + ef * bits_f32(0x35bfbe8eu));
}

// Sixteen consecutive f32 of global memory, 16-byte aligned: four 16-byte
// accesses on the device, one at a time on the host. They move values only.
GC_FN void row_store16(float* row, const float (&v)[16]) {
#if defined(__CUDACC__)
  float4* d = reinterpret_cast<float4*>(row);
  GC_UNROLL
  for (uint32_t i = 0; i < 4; ++i) d[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
#else
  for (uint32_t j = 0; j < 16; ++j) row[j] = v[j];
#endif
}

GC_FN void row_load16(const float* row, float (&v)[16]) {
#if defined(__CUDACC__)
  const float4* d = reinterpret_cast<const float4*>(row);
  GC_UNROLL
  for (uint32_t i = 0; i < 4; ++i) {
    const float4 x = d[i];
    v[4 * i] = x.x;
    v[4 * i + 1] = x.y;
    v[4 * i + 2] = x.z;
    v[4 * i + 3] = x.w;
  }
#else
  for (uint32_t j = 0; j < 16; ++j) v[j] = row[j];
#endif
}

// A K-major operand of `kRows` rows in 128-byte swizzled atoms (8 rows of 32
// words, each atom row's 16-byte units XORed with the row), every 32 words of
// depth a plane of `kRows · 32` words: the word holding BF16 elements `2w` and
// `2w + 1` of row `r` (the even one in the low half).
template <uint32_t kRows>
GC_FN uint32_t kword(uint32_t r, uint32_t w) {
  const uint32_t x = (w / 32) * kRows * 32 + (r / 8) * 256 + (r % 8) * 32 + w % 32;
  return x ^ ((x >> 3) & 28);
}

// Element `k` of row `r` of such an operand, as BF16 bits.
template <uint32_t kRows>
GC_FN uint32_t half_at(uint32_t r, uint32_t k) {
  return 2 * kword<kRows>(r, k / 2) + (k & 1);
}

// Tensor-memory lane of row `m` of an M-row accumulator: M = 64 takes the
// lower 16 lanes of each 32-lane quarter, M = 128 every lane.
template <uint32_t kM>
GC_FN uint32_t acc_lane(uint32_t m) {
  return kM == 64 ? 32 * (m / 16) + m % 16 : m;
}

template <uint32_t kNv>
struct Cols {
  static_assert(kNv == 128 || kNv == 64 || kNv == 32, "value slice");
  static constexpr uint32_t kSlices = kD / kNv;
  // Tensor memory: the state slice (M = 128, a column per value), then 128
  // columns for K Kᵀ | Q Kᵀ, then W, then W S; then `kNv` for U, then O.
  static constexpr uint32_t kState = 0;
  static constexpr uint32_t kR1 = kNv;
  static constexpr uint32_t kR2 = kNv + 128;
  static constexpr uint32_t kUsed = 2 * kNv + 128;
  static constexpr uint32_t kAlloc = kUsed <= 256 ? 256 : 512;
};

// The block's shared memory, every operand plane 1,024-byte aligned. `r0`
// holds K and Q, then A (f32, `kAStride` wide) beside L, then W beside L;
// `gq` and the start of `bgk` hold the decays between positions (f32,
// `kAStride` wide) while A and L are built; then `gq` holds the inverse's f32
// T while it is built, then γQ; `bgk` βγKᵀ, then Dᵀ; `dk` the inverse's
// products while it is built, then decayed Kᵀ.
template <uint32_t kNv>
struct alignas(1024) Shared {
  uint32_t r0[8192];
  uint32_t gq[4096];  // `bgk` follows: the decays run on into it
  uint32_t bgk[4096];
  uint32_t dk[4096];
  uint32_t bv[kNv * 32];
  uint32_t t[2048];
  uint32_t st[kNv * 64];
  float g[kC];
  float gam[kC];
  float dec[kC];
  float bg[kC];
  float beta[kC];
  uint64_t clocks[kGdnClockSlots];
  uint64_t bar;
  uint32_t tmem;
  uint32_t pad;
};

// Word offsets inside `r0`.
constexpr uint32_t kQb = 4096;
constexpr uint32_t kL = 6144;

// A thread's share of a chunk's inputs: keys and queries of key `t % 128` at
// positions `4 (t / 128 + 2i) + j`, values of column `t % kNv` at positions
// `4 (t / kNv + (256 / kNv) i) + j`, and position `t`'s write strength and
// decay.
template <uint32_t kNv>
struct Fetch {
  float k[8][4];
  float q[8][4];
  float v[kNv / 16][4];
  float beta;
  float alpha;
};

// The state stores a piece asks for after `done` of its positions: their
// addresses into `dst`, their count returned.
GC_FN uint32_t stores_after(const QwDnSeq& s, uint32_t done, uint64_t* dst) {
  uint32_t n = 0;
  if (s.live != 0 && s.live_after == done) dst[n++] = s.live;
  for (uint32_t i = 0; i < s.writes && i < 4; ++i)
    if (s.write_after[i] == done) dst[n++] = s.write_dst[i];
  return n;
}

// The forward over one block's piece, value head and slice. `Tc` is the
// tensor-core device; `Par` the phase runner; `F` a thread's `Fetch`.
template <uint32_t kNv, class Par, class Tc, class FetchAt>
GC_FN void chunk_body(const Qw4GdnChunkParams& p, uint32_t bx, uint32_t head, Shared<kNv>& s,
                      const Par& par, Tc& tc, FetchAt fetch_at) {
  using L = Cols<kNv>;
  static_assert(offsetof(Shared<kNv>, bgk) == offsetof(Shared<kNv>, gq) + sizeof(s.gq),
                "the decays run on from `gq` into `bgk`");
  const uint32_t piece_index = bx / L::kSlices;
  const uint32_t v0 = (bx % L::kSlices) * kNv;
  const QwDnSeq piece = p.pieces[piece_index];
  const uint32_t kh = head / 2;
  const uint32_t chunks = (piece.count + kC - 1) / kC;
  uint16_t* r0h = reinterpret_cast<uint16_t*>(s.r0);
  uint16_t* gqh = reinterpret_cast<uint16_t*>(s.gq);
  uint16_t* bgkh = reinterpret_cast<uint16_t*>(s.bgk);
  uint16_t* sth = reinterpret_cast<uint16_t*>(s.st);
  float* amat = reinterpret_cast<float*>(s.r0);   // [64][kAStride]
  float* tmat = reinterpret_cast<float*>(s.gq);   // [64][64]
  float* emat = reinterpret_cast<float*>(s.gq);   // [64][kAStride], into `bgk`
  float* xmat = reinterpret_cast<float*>(s.dk);   // [3][16][16]
  const uint64_t head_state = uint64_t(head) * kD * kD;
  auto state_row = [&](uint64_t base, uint32_t key) {
    return reinterpret_cast<float*>(base + p.state_offset) + head_state + uint64_t(key) * kD + v0;
  };
  // The key (lane) and first column a thread owns of an M = 128 accumulator,
  // and the row (when below 16 in its quarter) and column half of an M = 64 one.
  auto key_of = [](uint32_t t) { return 32 * ((t / 32) % 4) + t % 32; };
  auto half_of = [](uint32_t t) { return t / 128; };

  // Loads chunk `c`'s inputs for thread `t`, zeros past the piece.
  auto load = [&](uint32_t t, uint32_t c) {
    auto& f = fetch_at(t);
    const uint32_t n = piece.count - c * kC < kC ? piece.count - c * kC : kC;
    const uint64_t row0 = uint64_t(piece.first) + uint64_t(c) * kC;
    const uint32_t d = t % kD;
    GC_UNROLL
    for (uint32_t i = 0; i < 8; ++i)
      GC_UNROLL
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t r = 4 * (t / 128 + 2 * i) + j;
        const uint64_t at = (row0 + r) * (kKeyHeads * kD) + kh * kD + d;
        f.k[i][j] = r < n ? p.k[at] : 0.0f;
        f.q[i][j] = r < n ? p.q[at] : 0.0f;
      }
    const uint32_t col = t % kNv;
    GC_UNROLL
    for (uint32_t i = 0; i < kNv / 16; ++i)
      GC_UNROLL
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t r = 4 * (t / kNv + (kThreads / kNv) * i) + j;
        f.v[i][j] = r < n ? p.v[(row0 + r) * (kValueHeads * kD) + head * kD + v0 + col] : 0.0f;
      }
    if (t < kC) {
      f.beta = t < n ? p.beta[(row0 + t) * kValueHeads + head] : 0.0f;
      f.alpha = t < n ? p.alpha[(row0 + t) * kValueHeads + head] : 1.0f;
    }
  };

  // Stores the tensor-memory state slice after `done` positions, if the piece
  // asks for it there.
  auto store_state = [&](uint32_t t, uint32_t done) {
    uint64_t dst[5];
    const uint32_t n = stores_after(piece, done, dst);
    if (n == 0) return;
    const uint32_t key = key_of(t);
    for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
      const uint32_t col = half_of(t) * (kNv / 2) + c0;
      float v[16];
      tc.ld16(t, L::kState + col, v);
      for (uint32_t i = 0; i < n; ++i) {
        row_store16(state_row(dst[i], key) + col, v);
      }
    }
  };

  tc.clock_start();
  tc.init(par, s, L::kAlloc);
  // The entering state into tensor memory, and any store after no positions.
  par.run([&](uint32_t t) {
    tc.after_sync();
    const uint32_t key = key_of(t);
    for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
      const uint32_t col = half_of(t) * (kNv / 2) + c0;
      float v[16];
      if (piece.src != 0) {
        row_load16(state_row(piece.src, key) + col, v);
      } else {
        for (uint32_t j = 0; j < 16; ++j) v[j] = 0.0f;
      }
      tc.st16(t, L::kState + col, v);
    }
    tc.st_done();
    tc.before_sync();
    if (chunks > 0) load(t, 0);
  });
  par.run([&](uint32_t t) {
    tc.after_sync();
    store_state(t, 0);
    tc.before_sync();
  });
  tc.clock_mark(kClockEdges);

  for (uint32_t c = 0; c < chunks; ++c) {
    const uint32_t n = piece.count - c * kC < kC ? piece.count - c * kC : kC;
    // Gates: log decays and write strengths, padded rows 0 and 0.
    par.run([&](uint32_t t) {
      if (t < kC) {
        const auto& f = fetch_at(t);
        const float smallest = bits_f32(0x00800000u);
        const float a = f.alpha < smallest ? smallest : f.alpha;
        s.g[t] = t < n ? gate_log(a) : 0.0f;
        s.beta[t] = f.beta;
      }
    });
    par.run([&](uint32_t t) {
      if (t == 0) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < kC; ++r) {
          acc = acc + s.g[r];
          s.g[r] = acc;
        }
      }
    });
    // γ, the decays to the chunk's end, βγ; K and Q; the state's operand Sᵀ.
    par.run([&](uint32_t t) {
      tc.after_sync();
      if (t < kC) {
        s.gam[t] = gate_exp(s.g[t]);
        s.dec[t] = gate_exp(s.g[kC - 1] - s.g[t]);
        s.bg[t] = s.beta[t] * s.gam[t];
      }
      const auto& f = fetch_at(t);
      const uint32_t d = t % kD;
      GC_UNROLL
      for (uint32_t i = 0; i < 8; ++i)
        GC_UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t r = 4 * (t / 128 + 2 * i) + j;
          r0h[half_at<kC>(r, d)] = static_cast<uint16_t>(bf16_bits(f.k[i][j]));
          r0h[2 * kQb + half_at<kC>(r, d)] = static_cast<uint16_t>(bf16_bits(f.q[i][j]));
        }
      const uint32_t key = key_of(t);
      for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
        const uint32_t col = half_of(t) * (kNv / 2) + c0;
        float v[16];
        tc.ld16(t, L::kState + col, v);
        for (uint32_t j = 0; j < 16; ++j)
          sth[half_at<kNv>(col + j, key)] = static_cast<uint16_t>(bf16_bits(v[j]));
      }
      tc.proxy_fence();
      tc.before_sync();
    });
    tc.clock_mark(kClockStage);
    // K Kᵀ and Q Kᵀ; meanwhile the decays exp(G_r − G_j), j ≤ r: warp w takes
    // rows p and 63 − p for p = w, w + 8, …, their 65 entries a lane apart.
    par.run([&](uint32_t t) {
      tc.after_sync();
      if (t < 32) {
        tc.template mma<64, 64, 128>(t, L::kR1, s.r0, s.r0, false);
        tc.template mma<64, 64, 128>(t, L::kR1 + 64, s.r0 + kQb, s.r0, false);
        tc.commit(t, s.bar);
      }
      for (uint32_t pr = t / 32; pr < kC / 2; pr += kThreads / 32)
        for (uint32_t e = t % 32; e <= kC; e += 32) {
          const uint32_t r = e <= pr ? pr : kC - 1 - pr;
          const uint32_t j = e <= pr ? e : e - pr - 1;
          emat[r * kAStride + j] = gate_exp(s.g[r] - s.g[j]);
        }
    });
    par.run([&](uint32_t t) { tc.wait(t, s.bar); });
    tc.clock_mark(kClockFactors);
    // A (f32) and L (BF16) from them, the gates applied and the upper triangles zero.
    par.run([&](uint32_t t) {
      tc.after_sync();
      const uint32_t lane = t % 32, quarter = (t / 32) % 4, half = half_of(t);
      for (uint32_t c0 = 0; c0 < 32; c0 += 16) {
        float kk[16], qk[16];
        tc.ld16(t, L::kR1 + 32 * half + c0, kk);
        tc.ld16(t, L::kR1 + 64 + 32 * half + c0, qk);
        if (lane < 16) {
          const uint32_t r = 16 * quarter + lane;
          for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t j = 32 * half + c0 + i;
            const float e = j <= r ? emat[r * kAStride + j] : 0.0f;
            amat[r * kAStride + j] = j < r ? (s.beta[r] * kk[i]) * e : 0.0f;
            r0h[2 * kL + half_at<kC>(r, j)] = static_cast<uint16_t>(bf16_bits(j <= r ? qk[i] * e : 0.0f));
          }
        }
      }
      tc.proxy_fence();
      tc.before_sync();
    });
    tc.clock_mark(kClockMasks);
    // T = (I + A)⁻¹: each 16-block on the diagonal by forward substitution, a
    // column a thread; then the blocks below it, by diagonals, as
    // T_ij = −T_ii Σ_{k=j}^{i−1} A_ik T_kj.
    par.run([&](uint32_t t) {
      if (t < kC) {
        const uint32_t col = t, b = col / 16;
        float x[16];
        GC_UNROLL
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t row = 16 * b + i;
          float acc = 0.0f;
          GC_UNROLL
          for (uint32_t j = 0; j < i; ++j)
            if (16 * b + j >= col) acc = acc + amat[row * kAStride + 16 * b + j] * x[j];
          x[i] = row < col ? 0.0f : (row == col ? 1.0f : -acc);
        }
        GC_UNROLL
        for (uint32_t i = 0; i < 16; ++i) tmat[(16 * b + i) * kC + col] = x[i];
      }
    });
    for (uint32_t level = 1; level < 4; ++level) {
      const uint32_t blocks = 4 - level;
      // X_ij = Σ_{k=16j}^{16i−1} A[row][k] T[k][col], k ascending.
      par.run([&](uint32_t t) {
        for (uint32_t idx = t; idx < blocks * 256; idx += kThreads) {
          const uint32_t blk = idx / 256, i = blk + level, j = blk;
          const uint32_t rr = (idx % 256) / 16, cc = idx % 16;
          const uint32_t row = 16 * i + rr, col = 16 * j + cc;
          float acc = 0.0f;
          for (uint32_t k = 16 * j; k < 16 * i; ++k) acc = acc + amat[row * kAStride + k] * tmat[k * kC + col];
          xmat[blk * 256 + rr * 16 + cc] = acc;
        }
      });
      // T_ij[row][col] = −Σ_{k=16i}^{row} T[row][k] X_ij[k − 16i][col].
      par.run([&](uint32_t t) {
        for (uint32_t idx = t; idx < blocks * 256; idx += kThreads) {
          const uint32_t blk = idx / 256, i = blk + level, j = blk;
          const uint32_t rr = (idx % 256) / 16, cc = idx % 16;
          const uint32_t row = 16 * i + rr, col = 16 * j + cc;
          float acc = 0.0f;
          for (uint32_t k = 16 * i; k <= row; ++k) acc = acc + tmat[row * kC + k] * xmat[blk * 256 + (k - 16 * i) * 16 + cc];
          tmat[row * kC + col] = -acc;
        }
      });
    }
    // T's operand (zero above the diagonal), βγKᵀ and βVᵀ.
    par.run([&](uint32_t t) {
      for (uint32_t m = 0; m < 4; ++m) {
        const uint32_t x = t * 4 + m * 1024, r = x / kC, k = x % kC;
        uint32_t h[4];
        for (uint32_t j = 0; j < 4; ++j) h[j] = k + j <= r ? bf16_bits(tmat[r * kC + k + j]) : 0u;
        s.t[kword<kC>(r, k / 2)] = h[0] | (h[1] << 16);
        s.t[kword<kC>(r, k / 2) + 1] = h[2] | (h[3] << 16);
      }
      const auto& f = fetch_at(t);
      const uint32_t d = t % kD;
      GC_UNROLL
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t r = 4 * (t / 128 + 2 * i);
        uint32_t h[4];
        GC_UNROLL
        for (uint32_t j = 0; j < 4; ++j) h[j] = bf16_bits(s.bg[r + j] * f.k[i][j]);
        s.bgk[kword<kD>(d, r / 2)] = h[0] | (h[1] << 16);
        s.bgk[kword<kD>(d, r / 2) + 1] = h[2] | (h[3] << 16);
      }
      const uint32_t col = t % kNv;
      GC_UNROLL
      for (uint32_t i = 0; i < kNv / 16; ++i) {
        const uint32_t r = 4 * (t / kNv + (kThreads / kNv) * i);
        uint32_t h[4];
        GC_UNROLL
        for (uint32_t j = 0; j < 4; ++j) h[j] = bf16_bits(s.beta[r + j] * f.v[i][j]);
        s.bv[kword<kNv>(col, r / 2)] = h[0] | (h[1] << 16);
        s.bv[kword<kNv>(col, r / 2) + 1] = h[2] | (h[3] << 16);
      }
      tc.proxy_fence();
      tc.before_sync();
    });
    tc.clock_mark(kClockInverse);
    // W = T (βγK) and U = T (βV); meanwhile γQ and decayed Kᵀ, then the next
    // chunk's loads.
    par.run([&](uint32_t t) {
      tc.after_sync();
      if (t < 32) {
        tc.template mma<64, 128, 64>(t, L::kR1, s.t, s.bgk, false);
        tc.template mma<64, kNv, 64>(t, L::kR2, s.t, s.bv, false);
        tc.commit(t, s.bar);
      }
      const auto& f = fetch_at(t);
      const uint32_t d = t % kD;
      GC_UNROLL
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t r = 4 * (t / 128 + 2 * i);
        uint32_t h[4];
        GC_UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
          gqh[half_at<kC>(r + j, d)] = static_cast<uint16_t>(bf16_bits(s.gam[r + j] * f.q[i][j]));
          h[j] = bf16_bits(s.dec[r + j] * f.k[i][j]);
        }
        s.dk[kword<kD>(d, r / 2)] = h[0] | (h[1] << 16);
        s.dk[kword<kD>(d, r / 2) + 1] = h[2] | (h[3] << 16);
      }
      tc.proxy_fence();
      if (c + 1 < chunks) load(t, c + 1);
    });
    par.run([&](uint32_t t) { tc.wait(t, s.bar); });
    tc.clock_mark(kClockWu);
    // W's operand.
    par.run([&](uint32_t t) {
      tc.after_sync();
      const uint32_t lane = t % 32, quarter = (t / 32) % 4, half = half_of(t);
      for (uint32_t c0 = 0; c0 < 64; c0 += 16) {
        float w[16];
        tc.ld16(t, L::kR1 + 64 * half + c0, w);
        if (lane < 16) {
          const uint32_t r = 16 * quarter + lane;
          for (uint32_t j = 0; j < 16; j += 4) {
            const uint32_t k = 64 * half + c0 + j;
            s.r0[kword<kC>(r, k / 2)] = bf16_bits(w[j]) | (bf16_bits(w[j + 1]) << 16);
            s.r0[kword<kC>(r, k / 2) + 1] = bf16_bits(w[j + 2]) | (bf16_bits(w[j + 3]) << 16);
          }
        }
      }
      tc.proxy_fence();
      tc.before_sync();
    });
    // W S.
    par.run([&](uint32_t t) {
      tc.after_sync();
      if (t < 32) {
        tc.template mma<64, kNv, 128>(t, L::kR1, s.r0, s.st, false);
        tc.commit(t, s.bar);
      }
    });
    par.run([&](uint32_t t) { tc.wait(t, s.bar); });
    tc.clock_mark(kClockWs);
    // D = U − W S, as Dᵀ's operand; the state decayed by γ_last in place.
    par.run([&](uint32_t t) {
      tc.after_sync();
      const uint32_t lane = t % 32, quarter = (t / 32) % 4, half = half_of(t);
      for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
        const uint32_t col = half * (kNv / 2) + c0;
        float u[16], ws[16];
        tc.ld16(t, L::kR2 + col, u);
        tc.ld16(t, L::kR1 + col, ws);
        if (lane < 16) {
          const uint32_t r = 16 * quarter + lane;
          for (uint32_t j = 0; j < 16; ++j)
            bgkh[half_at<kNv>(col + j, r)] = static_cast<uint16_t>(bf16_bits(u[j] - ws[j]));
        }
      }
      const float last = s.gam[kC - 1];
      for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
        const uint32_t col = half * (kNv / 2) + c0;
        float v[16];
        tc.ld16(t, L::kState + col, v);
        for (uint32_t j = 0; j < 16; ++j) v[j] = last * v[j];
        tc.st16(t, L::kState + col, v);
      }
      tc.st_done();
      tc.proxy_fence();
      tc.before_sync();
    });
    tc.clock_mark(kClockDelta);
    // O = (γQ) S + L D into U's columns; S += (decayed K)ᵀ D.
    par.run([&](uint32_t t) {
      tc.after_sync();
      if (t < 32) {
        tc.template mma<64, kNv, 128>(t, L::kR2, s.gq, s.st, false);
        tc.template mma<64, kNv, 64>(t, L::kR2, s.r0 + kL, s.bgk, true);
        tc.template mma<128, kNv, 64>(t, L::kState, s.dk, s.bgk, true);
        tc.commit(t, s.bar);
      }
    });
    par.run([&](uint32_t t) { tc.wait(t, s.bar); });
    tc.clock_mark(kClockUpdate);
    // Outputs, and the state where the piece stores it.
    par.run([&](uint32_t t) {
      tc.after_sync();
      const uint32_t lane = t % 32, quarter = (t / 32) % 4, half = half_of(t);
      for (uint32_t c0 = 0; c0 < kNv / 2; c0 += 16) {
        const uint32_t col = half * (kNv / 2) + c0;
        float o[16];
        tc.ld16(t, L::kR2 + col, o);
        const uint32_t r = 16 * quarter + lane;
        if (lane < 16 && r < n && c * kC + r >= piece.out_from) {
          float* row = p.out + (uint64_t(piece.first) + uint64_t(c) * kC + r) * (kValueHeads * kD) +
                       head * kD + v0 + col;
          for (uint32_t j = 0; j < 16; ++j) o[j] = bf16_round(o[j]);
          row_store16(row, o);
        }
      }
      store_state(t, c * kC + n);
      tc.before_sync();
    });
    tc.clock_mark(kClockStore);
  }
  tc.finish(par, s, L::kAlloc);
  tc.clock_mark(kClockEdges);
  tc.clock_flush(p.clocks, bx, head);
}

}  // namespace gdnc
