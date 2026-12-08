// The Qwen4 kernels' bodies for the n-gram injection, the residual mixer and the
// DeltaNet's small kernels: one source for the device and for the host check
// (`eidola-engine-cuda`'s `oracle/qwen4_launch_host.cc`). Every one is
// bit-identical to a function of `eidola-engine-model`'s `src/qwen4/`, named
// beside it, written from `ds_numeric.cuh` and IEEE `+ - * /` in the
// reference's order, with `qwen_ops.cuh`'s helpers. The `exact` profile fuses
// and reorders nothing.
//
// The shapes are `qwen_ops.cuh`'s: a thread a unit (`*_thread`), or a block or
// a warp through phases (`ds::Par`, `qwk::WarpPar`) with what crosses a phase
// in its shared struct. A row's result is its own: a thread or block reads its
// own row's arrays (and the weights) and writes its own row's outputs.
#pragma once

#include "qwen4_abi.cuh"
#include "qwen_ops.cuh"

namespace q4k {

constexpr uint32_t kElementThreads = qwk::kElementThreads;
constexpr uint32_t kBlockThreads = qwk::kBlockThreads;
constexpr uint32_t kWarp = qwk::kWarp;
// The threads of a per-stream block.
constexpr uint32_t kUnitThreads = 256;

// The stored bits of a BF16 result.
DS_FN uint16_t store(float x) { return ds::bf16_store(x); }
DS_FN float value(uint16_t b) { return ds::bf16_value(b); }

// ---- BF16 rounding in one conversion (`round_bf16`) ----
//
// `ds::bf16_round` on the device in one `cvt.rn.bf16.f32` in place of its six
// integer instructions. Both round to nearest, ties to even, subnormals kept,
// overflow to infinity; a NaN stays a NaN (the conversion's is canonical,
// `ds::bf16_round`'s keeps its payload's high bits), and every store writes a
// NaN as 0x7fc0. `qwen4_fn_probe.cu` checks the two equal on the device over
// all 2³² inputs, NaN as a class. The host takes `ds::bf16_round`.
DS_FN float round_bf16(float x) {
#if defined(__CUDA_ARCH__)
  uint16_t b;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
#else
  return ds::bf16_round(x);
#endif
}

// `ds::rms_element` with `round_bf16`.
DS_FN float rms_element_bf16(float x, float factor, float weight) {
  return round_bf16(weight * (x * factor));
}

// ---- the logistic functions' BF16 results (`sigmoid_r`, `silu_r`, `mul_sigmoid_r`) ----
//
// `bf16(sigmoid32(x))`, `bf16(silu32(x))` and `bf16(n · sigmoid32(z))` of
// BF16-valued `x`, `n` and `z`: the reference's f64 functions
// (`ds_numeric.cuh`), whose every call costs about a hundred f64
// instructions. With `kFast` (the fast profile's entries, on the device) each
// first takes an f32 path through `ex2.approx.f32` and `rcp.approx.f32`, and
// keeps its result unless that result lies near a BF16 rounding boundary, where
// it takes the f64 function instead. The host, and every entry without
// `kFast`, take the f64 function alone.
//
// The f32 path for `|x| ≤ 64` (`e = exp(−x)`, `L = log2 e = Lh + Ll`, `Lh`
// with 15 significant bits), each step's error relative unless said:
//
// 1. `a = −x · Lh` is exact: 8 significant bits times 15, `|a| < 93`;
// 2. `n = rint(a)` and `a − n` are exact, `|a − n| ≤ 1/2`;
// 3. `r = (a − n) + (−x · Ll)` lies within 1.01 · 2⁻²⁵ (absolute) of
//    `r* = −x · L − n`: the sum's half ulp, the product's, `Ll`'s own error;
// 4. `p = ex2.approx(r)` is within 2 ulp of `2^r` correctly rounded (PTX ISA),
//    2.5 ulp of `2^r`, at most 2.5 · 2⁻²³ for `p ∈ [2^-½, 2^½]`; with step 3,
//    `p = 2^{r*} (1 + ε)`, `|ε| ≤ 2⁻²¹·⁵⁸`;
// 5. `e = p · 2ⁿ` is exact (a normal result, `|n| ≤ 93`): `exp(−x) (1 + ε)`;
// 6. `d = 1 + e`: within 2⁻²¹·³³ of `1 + exp(−x)` (the sum's rounding);
// 7. `s = rcp.approx(d)` is within 1 ulp of `1 / d` (PTX ISA): `s` is within
//    2⁻²⁰·⁹³ of `σ(x)`;
// 8. `y = x · s` (`silu`) or `n · s` (the gate) rounds once more: 2⁻²⁰·⁷⁷.
//
// The f64 function's f32 result is within 2⁻²³ of the same value (2⁻⁴⁸ before
// its rounding to f32, the gate's two f32 roundings after). The two f32 values
// are then within 2⁻²⁰·⁴⁹ of each other, at most 11.4 ulp of `y` (5.7 ulp
// where `y` is subnormal). BF16 rounding changes only across a midpoint, an
// f32 value whose low 16 bits are 0x8000; a `y` whose low 16 bits lie more
// than `kFnGuard` = 64 ulp from 0x8000 has no midpoint within 64 ulp, more
// than five times the bound, so both round to the same BF16. Within the guard,
// past `|x| > 64`, for a non-finite input and for `|y| ≥ 2¹²⁷` the f64
// function decides. The kernels store the result through `store`, which
// writes every NaN as one.
//
// `qwen4_fn_probe.cu` checks each function against the f64 one on the device
// over every input: the 2¹⁶ BF16 values for `sigmoid_r` and `silu_r`, the 2³²
// pairs for `mul_sigmoid_r`. The executor runs it before the fast profile
// serves.
constexpr uint32_t kFnGuard = 64;
constexpr float kFnLimit = 64.0f;
constexpr float kLog2eHi = 0x1.7154p+0f;
constexpr float kLog2eLo = 0x1.d94aep-18f;

// Whether `y` takes the f64 function: within `guard` ulp of a BF16 midpoint,
// or not below 2¹²⁷ in magnitude (non-finite included).
DS_FN bool fn_near_midpoint(float y, uint32_t guard) {
  const uint32_t lo = ds::f32_bits(y) & 0xffffu;
  const uint32_t d = lo > 0x8000u ? lo - 0x8000u : 0x8000u - lo;
  return d <= guard || !(ds::abs32(y) < 0x1p127f);
}

#if defined(__CUDA_ARCH__)
DS_DEV float fn_ex2(float r) {
  float p;
  asm("ex2.approx.f32 %0, %1;" : "=f"(p) : "f"(r));
  return p;
}
DS_DEV float fn_rcp(float d) {
  float s;
  asm("rcp.approx.f32 %0, %1;" : "=f"(s) : "f"(d));
  return s;
}
// `σ(x)` on the f32 path (steps 1–7), or false past its range.
DS_DEV bool fn_sigmoid(float x, float& s) {
  if (!(ds::abs32(x) <= kFnLimit)) return false;
  const float a = __fmul_rn(-x, kLog2eHi);
  const int n = __float2int_rn(a);
  const float r = __fadd_rn(__fsub_rn(a, static_cast<float>(n)), __fmul_rn(-x, kLog2eLo));
  const float e = __int_as_float(__float_as_int(fn_ex2(r)) + (n << 23));
  s = fn_rcp(__fadd_rn(1.0f, e));
  return true;
}
// The f32 path's BF16 results with a guard of `guard` ulp (`kFnGuard` in the
// kernels, the probe's own in `qwen4_fn_probe.cu`), or false where the f64
// function decides.
DS_DEV bool sigmoid_f32(float x, uint32_t guard, float& out) {
  float s;
  if (!fn_sigmoid(x, s) || fn_near_midpoint(s, guard)) return false;
  out = ds::bf16_round(s);
  return true;
}
DS_DEV bool silu_f32(float x, uint32_t guard, float& out) {
  float s;
  if (!fn_sigmoid(x, s)) return false;
  const float y = __fmul_rn(x, s);
  if (fn_near_midpoint(y, guard)) return false;
  out = ds::bf16_round(y);
  return true;
}
DS_DEV bool mul_sigmoid_f32(float n, float z, uint32_t guard, float& out) {
  float s;
  if (!fn_sigmoid(z, s)) return false;
  const float y = __fmul_rn(n, s);
  if (fn_near_midpoint(y, guard)) return false;
  out = ds::bf16_round(y);
  return true;
}
#endif

template <bool kFast>
DS_FN float sigmoid_r(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  if (kFast && sigmoid_f32(x, kFnGuard, y)) return y;
#endif
  return ds::bf16_round(ds::sigmoid32(x));
}

template <bool kFast>
DS_FN float silu_r(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  if (kFast && silu_f32(x, kFnGuard, y)) return y;
#endif
  return ds::bf16_round(ds::silu32(x));
}

// The f64 function's gate from `σ(z)` = `ds::sigmoid32(z)`: the probe's sweep
// takes it with `σ(z)` from a table of `ds::sigmoid32`.
DS_FN float mul_sigmoid_exact(float n, float sigma) { return ds::bf16_round(n * sigma); }

template <bool kFast>
DS_FN float mul_sigmoid_r(float n, float z) {
#if defined(__CUDA_ARCH__)
  float y;
  if (kFast && mul_sigmoid_f32(n, z, kFnGuard, y)) return y;
#endif
  return mul_sigmoid_exact(n, ds::sigmoid32(z));
}

// `ds::pinned_sum` of `k ≤ 16` terms held in registers: the 16 lanes only
// when the terms fill them, else the tail alone, after +0.
DS_FN float pinned_sum_16(const float (&x)[16], uint32_t k) {
  float acc[16];
  for (uint32_t j = 0; j < 16; ++j) acc[j] = k == 16 ? 0.0f + x[j] : 0.0f;
  for (uint32_t w = 8; w > 0; w >>= 1) {
    for (uint32_t j = 0; j < w; ++j) acc[j] = acc[j] + acc[j + w];
  }
  float tail = 0.0f;
  for (uint32_t j = 0; j < 16; ++j) {
    if (k < 16 && j < k) tail = tail + x[j];
  }
  return acc[0] + tail;
}

// A staged unit's sums in the pinned order (`tensor::dot` of the unit with
// itself, `numeric::pinned_sum`): lane `l < 16` adds the terms `i ≡ l (mod 16)`
// of the full 16-wide chunks from +0 in ascending `i`; the tail is added from
// +0 left to right; `pinned_reduce` takes the lanes through the halving tree
// and adds the tail last. `square` takes each term's square (rounded) first.
DS_FN float unit_lane(const uint16_t* buf, uint32_t n, uint32_t l, bool square) {
  float acc = 0.0f;
  const uint32_t full = n & ~15u;
  for (uint32_t i = l; i < full; i += 16) {
    const float v = value(buf[i]);
    acc = acc + (square ? v * v : v);
  }
  return acc;
}
DS_FN float unit_tail(const uint16_t* buf, uint32_t n, bool square) {
  float tail = 0.0f;
  for (uint32_t i = n & ~15u; i < n; ++i) {
    const float v = value(buf[i]);
    tail = tail + (square ? v * v : v);
  }
  return tail;
}
DS_FN float unit_reduce(const float* lanes, float tail) {
  float acc[16];
  for (uint32_t j = 0; j < 16; ++j) acc[j] = lanes[j];
  return ds::pinned_reduce(acc, tail);
}

// ---- the hashed n-gram embedding (`ngram::row_ids`, `NgramTable::row_into`) ----

// Element `bx · 256 + t` of row `row`'s `E`.
DS_FN void ngram_gather_thread(const Qw4NgramGatherParams& p, uint32_t bx, uint32_t row,
                               uint32_t t) {
  const uint32_t n = p.ngram_size;
  const uint32_t heads = (n - 1) * p.heads_per_ngram;
  const uint32_t i = bx * kElementThreads + t;
  if (row >= p.rows || i >= heads * p.head_dim) return;
  const uint32_t h = i / p.head_dim;
  // `c_0` the token, `c_s` the raw id `s` back unless a reset token was met
  // closer to the token.
  uint64_t c[QW4_NGRAM_MAX];
  c[0] = p.tokens[row];
  const uint32_t* ctx = p.context + static_cast<uint64_t>(row) * (n - 1);
  bool crossed = false;
  for (uint32_t s = 1; s < n; ++s) {
    const uint32_t prev = ctx[n - 1 - s];
    c[s] = crossed ? p.reset_token : prev;
    crossed = crossed || prev == p.reset_token;
  }
  const uint32_t order = 2 + h / p.heads_per_ngram;
  uint64_t mixed = c[0] * p.multipliers[0];
  for (uint32_t o = 2; o <= order; ++o) mixed ^= c[o - 1] * p.multipliers[o - 1];
  const uint64_t id = p.offsets[h] + mixed % p.sizes[h];
  uint16_t* out = p.out + static_cast<uint64_t>(row) * p.out_stride + i;
  if (id >= p.table_rows) {
    if (i % p.head_dim == 0) ds::status_or(p.status, QW4_STATUS_BAD_ROW);
    *out = 0;
    return;
  }
  const uint8_t code = p.table[id * p.head_dim + i % p.head_dim];
  *out = store(ds::bf16_round(ds::e4m3_decode(code) * p.scale));
}

// ---- the injection's gate (`ngram::inject` up to `N`) ----

struct NgramGateShared {
  uint16_t k[QW4_HIDDEN_MAX];
  uint16_t q[QW4_HIDDEN_MAX];
  float lanes[2][16];
  float tail[2];
  float r[2];
  float sigma;
};

// Block (row, stream `s`).
template <class P>
DS_DEV void ngram_gate_block(const Qw4NgramGateParams& p, uint32_t row, uint32_t s, const P& par,
                             NgramGateShared& sh) {
  const uint32_t n = p.hidden;
  const uint32_t width = p.streams * n;
  const uint64_t w0 = static_cast<uint64_t>(s) * n;
  const uint16_t* key = p.key + static_cast<uint64_t>(row) * p.key_stride + w0;
  const uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + w0;
  const uint16_t* v = p.value + static_cast<uint64_t>(row) * p.value_stride;
  constexpr uint32_t T = kUnitThreads;
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < n; i += T) {
      sh.k[i] = key[i];
      sh.q[i] = h[i];
    }
  });
  // The key's and the query's norms.
  par.run([&](uint32_t t) {
    if (t < 32) {
      sh.lanes[t / 16][t % 16] = unit_lane(t < 16 ? sh.k : sh.q, n, t % 16, true);
    } else if (t < 34) {
      sh.tail[t - 32] = unit_tail(t == 32 ? sh.k : sh.q, n, true);
    }
  });
  par.run([&](uint32_t t) {
    if (t < 2) sh.r[t] = ds::rms_factor(unit_reduce(sh.lanes[t], sh.tail[t]), n, p.eps);
  });
  // `bf16(K ⊙ Q)`, over the staged key.
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < n; i += T) {
      const float k = ds::rms_element(value(sh.k[i]), sh.r[0], p.norm_key[w0 + i]);
      const float q = ds::rms_element(value(sh.q[i]), sh.r[1], p.norm_query[w0 + i]);
      sh.k[i] = store(ds::bf16_round(k * q));
    }
  });
  par.run([&](uint32_t t) {
    if (t < 16) {
      sh.lanes[0][t] = unit_lane(sh.k, n, t, false);
    } else if (t == 16) {
      sh.tail[0] = unit_tail(sh.k, n, false);
    }
  });
  par.run([&](uint32_t t) {
    if (t != 0) return;
    const float root = static_cast<float>(sqrt(static_cast<double>(n)));
    const float d = ds::bf16_round(ds::bf16_round(unit_reduce(sh.lanes[0], sh.tail[0])) / root);
    const float mag = ds::bf16_round(sqrtf(ds::bf16_round(ds::max32(ds::abs32(d), 1e-6f))));
    const float sign = d > 0.0f ? 1.0f : d < 0.0f ? -1.0f : 0.0f;
    sh.sigma = ds::bf16_round(ds::sigmoid32(ds::bf16_round(mag * sign)));
  });
  // `G = bf16(σ · V)`, stored and staged.
  par.run([&](uint32_t t) {
    uint16_t* g = p.g + static_cast<uint64_t>(row) * p.g_stride + w0;
    for (uint32_t i = t; i < n; i += T) {
      const uint16_t b = store(ds::bf16_round(sh.sigma * value(v[i])));
      g[i] = b;
      sh.k[i] = b;
    }
  });
  par.run([&](uint32_t t) {
    if (t < 16) {
      sh.lanes[0][t] = unit_lane(sh.k, n, t, true);
    } else if (t == 16) {
      sh.tail[0] = unit_tail(sh.k, n, true);
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0) sh.r[0] = ds::rms_factor(unit_reduce(sh.lanes[0], sh.tail[0]), n, p.eps);
  });
  // `N = zrms(G)` into the row's convolution row.
  par.run([&](uint32_t t) {
    const uint64_t at = static_cast<uint64_t>(p.window[row]) + p.dilation * (p.taps - 1);
    float* out = p.conv + at * width + w0;
    for (uint32_t i = t; i < n; i += T) {
      out[i] = ds::rms_element(value(sh.k[i]), sh.r[0], p.norm_conv[w0 + i]);
    }
  });
}

// ---- the injection's convolution and add (`ngram::inject` from `N`) ----

// Channel `bx · 256 + t` of row `row`.
template <bool kFast>
DS_FN void ngram_inject_thread(const Qw4NgramInjectParams& p, uint32_t bx, uint32_t row,
                               uint32_t t) {
  const uint32_t c = bx * kElementThreads + t;
  if (row >= p.rows || c >= p.width) return;
  const uint64_t w0 = p.window[row];
  const float* w = p.conv_w + static_cast<uint64_t>(c) * p.taps;
  float acc = w[0] * p.conv[w0 * p.width + c];
  for (uint32_t j = 1; j < p.taps; ++j) {
    acc = acc + w[j] * p.conv[(w0 + static_cast<uint64_t>(p.dilation) * j) * p.width + c];
  }
  const float conv = silu_r<kFast>(ds::bf16_round(acc));
  const float g = value(p.g[static_cast<uint64_t>(row) * p.g_stride + c]);
  uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + c;
  *h = store(ds::bf16_round(value(*h) + ds::bf16_round(g + conv)));
}

// ---- the residual mixer's combine and norm (`mixer::combine`, `mix` step 1) ----

struct MixInShared {
  uint16_t row[QW4_HIDDEN_MAX];
  float norm[QW4_HIDDEN_MAX];
  float lanes[16];
  float tail;
  float r;
};

// Elements a thread reads before it stores any (`mix_in_block`): a row of
// 2,048 in one batch.
constexpr uint32_t kMixBatch = 8;
// Partial sums of a split block output a thread reads at once, for each of its
// elements.
constexpr uint32_t kMixSplits = 4;

// Block (row, stream `s`), three phases after the combine: the norm's lanes,
// its factor, the normed row. The combine reads everything the block reads
// from memory at once (the stream's row of `h`, the block output, the norm's
// weights) a batch at a time: a split block output `kMixSplits` partial sums
// at a time for all of a batch's elements, each element's sum
// `y_0 + y_1 + …` in split order from the first and rounded once.
template <class P>
DS_DEV void mix_in_block(const Qw4MixInParams& p, uint32_t row, uint32_t s, const P& par,
                         MixInShared& sh) {
  const uint32_t n = p.hidden;
  const uint64_t w0 = static_cast<uint64_t>(s) * n;
  uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + w0;
  const bool combine = p.source != QW4_MIX_NONE;
  constexpr uint32_t T = kUnitThreads;
  par.run([&](uint32_t t) {
    const float beta = combine ? value(p.beta[static_cast<uint64_t>(row) * p.beta_stride + s]) : 0.0f;
    for (uint32_t i0 = t; i0 < n; i0 += T * kMixBatch) {
    // Past the row a lane reads the last element again, and stores nothing.
    uint32_t at[kMixBatch];
    for (uint32_t b = 0; b < kMixBatch; ++b) at[b] = ds::min_u32(i0 + b * T, n - 1);
    uint16_t x[kMixBatch];
    float y[kMixBatch];
    float w[kMixBatch];
    for (uint32_t b = 0; b < kMixBatch; ++b) {
      x[b] = h[at[b]];
      w[b] = p.hn != nullptr ? p.norm[w0 + at[b]] : 0.0f;
      y[b] = p.source == QW4_MIX_BF16 ? value(p.y[static_cast<uint64_t>(row) * p.y_stride + at[b]])
                                      : 0.0f;
    }
    if (p.source == QW4_MIX_PARTS) {
      const float* y0 = p.y_parts + static_cast<uint64_t>(row) * n;
      const uint64_t step = static_cast<uint64_t>(p.part_rows) * n;
      for (uint32_t s0 = 0; s0 < p.splits; s0 += kMixSplits) {
        float v[kMixSplits][kMixBatch];
        for (uint32_t j = 0; j < kMixSplits; ++j) {
          const uint32_t sp = ds::min_u32(s0 + j, p.splits - 1);
          for (uint32_t b = 0; b < kMixBatch; ++b) v[j][b] = y0[sp * step + at[b]];
        }
        for (uint32_t j = 0; j < kMixSplits; ++j) {
          if (s0 + j >= p.splits) continue;
          for (uint32_t b = 0; b < kMixBatch; ++b) y[b] = s0 + j == 0 ? v[j][b] : y[b] + v[j][b];
        }
      }
      for (uint32_t b = 0; b < kMixBatch; ++b) y[b] = ds::bf16_round(y[b]);
    }
    for (uint32_t b = 0; b < kMixBatch; ++b) {
      const uint32_t i = i0 + b * T;
      if (i >= n) continue;
      if (combine) {
        x[b] = store(ds::bf16_round(value(x[b]) + ds::bf16_round(y[b] * beta)));
        h[i] = x[b];
      }
      sh.row[i] = x[b];
      sh.norm[i] = w[b];
    }
    }
  });
  if (p.hn == nullptr) return;
  par.run([&](uint32_t t) {
    if (t < 16) {
      sh.lanes[t] = unit_lane(sh.row, n, t, true);
    } else if (t == 16) {
      sh.tail = unit_tail(sh.row, n, true);
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0) sh.r = ds::rms_factor(unit_reduce(sh.lanes, sh.tail), n, p.eps);
  });
  par.run([&](uint32_t t) {
    uint16_t* hn = p.hn + static_cast<uint64_t>(row) * p.hn_stride + w0;
    for (uint32_t i = t; i < n; i += T) hn[i] = store(ds::rms_element(value(sh.row[i]), sh.r, sh.norm[i]));
  });
}

// ---- the combine and norm at many rows (`eidola_qwen4_mix_in_rows`) ----

// A (row, stream) item's norm sums and factor.
struct MixInRowsShared {
  float lanes[16];
  float tail;
  float r;
};

// (row, stream) items of a block of `kBlockThreads`: a half-warp each.
constexpr uint32_t kMixRowsItems = kBlockThreads / 16;

// Element `k` of lane `l`'s share of a row of `n` with `full` = `n & ~15`:
// its pinned lane's `16k + l` while they last, then (lane 0) the tail.
DS_FN uint32_t mix_rows_element(uint32_t k, uint32_t l, uint32_t full) {
  return k < full / 16 ? 16 * k + l : full + (k - full / 16);
}

// `mix_in_block`'s bits for items `item0` and `item0 + 1` (item `row ·
// streams + s`), a half-warp each: lane `l < 16` of an item combines the
// elements `i ≡ l (mod 16)` of the full chunks in ascending order (lane 0 then
// the tail), adding each square to its pinned lane's sum (the tail's to the
// tail's) as it goes, so each sum is the pinned order's with no staging; lane 0
// reduces, and each lane writes its elements' norm, reading back the row it
// wrote. The loads run `kMixBatch` elements ahead, as the block form's.
template <class P>
DS_DEV void mix_in_rows(const Qw4MixInParams& p, uint64_t item0, const P& par,
                        MixInRowsShared (&sh)[2]) {
  const uint64_t items = static_cast<uint64_t>(p.rows) * p.streams;
  const uint32_t n = p.hidden;
  const uint32_t full = n & ~15u;
  const bool combine = p.source != QW4_MIX_NONE;
  const bool norm = p.hn != nullptr;
  par.run([&](uint32_t lane) {
    const uint64_t item = item0 + lane / 16;
    if (item >= items) return;
    const uint32_t l = lane % 16;
    const uint32_t row = static_cast<uint32_t>(item / p.streams);
    const uint32_t s = static_cast<uint32_t>(item % p.streams);
    const uint64_t w0 = static_cast<uint64_t>(s) * n;
    uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + w0;
    const float beta = combine ? value(p.beta[static_cast<uint64_t>(row) * p.beta_stride + s]) : 0.0f;
    const uint32_t mine = full / 16 + (l == 0 ? n - full : 0);
    float acc = 0.0f;
    float tail = 0.0f;
    for (uint32_t k0 = 0; k0 < mine; k0 += kMixBatch) {
      // Past its share a lane reads its last element again, and stores nothing.
      uint32_t at[kMixBatch];
      for (uint32_t b = 0; b < kMixBatch; ++b) {
        at[b] = mix_rows_element(ds::min_u32(k0 + b, mine - 1), l, full);
      }
      uint16_t x[kMixBatch];
      float y[kMixBatch];
      for (uint32_t b = 0; b < kMixBatch; ++b) {
        x[b] = h[at[b]];
        y[b] = p.source == QW4_MIX_BF16 ? value(p.y[static_cast<uint64_t>(row) * p.y_stride + at[b]])
                                        : 0.0f;
      }
      if (p.source == QW4_MIX_PARTS) {
        const float* y0 = p.y_parts + static_cast<uint64_t>(row) * n;
        const uint64_t step = static_cast<uint64_t>(p.part_rows) * n;
        for (uint32_t s0 = 0; s0 < p.splits; s0 += kMixSplits) {
          float v[kMixSplits][kMixBatch];
          for (uint32_t j = 0; j < kMixSplits; ++j) {
            const uint32_t sp = ds::min_u32(s0 + j, p.splits - 1);
            for (uint32_t b = 0; b < kMixBatch; ++b) v[j][b] = y0[sp * step + at[b]];
          }
          for (uint32_t j = 0; j < kMixSplits; ++j) {
            if (s0 + j >= p.splits) continue;
            for (uint32_t b = 0; b < kMixBatch; ++b) y[b] = s0 + j == 0 ? v[j][b] : y[b] + v[j][b];
          }
        }
        for (uint32_t b = 0; b < kMixBatch; ++b) y[b] = ds::bf16_round(y[b]);
      }
      for (uint32_t b = 0; b < kMixBatch; ++b) {
        if (k0 + b >= mine) continue;
        if (combine) {
          x[b] = store(ds::bf16_round(value(x[b]) + ds::bf16_round(y[b] * beta)));
          h[at[b]] = x[b];
        }
        const float v = value(x[b]);
        if (k0 + b < full / 16) {
          acc = acc + v * v;
        } else {
          tail = tail + v * v;
        }
      }
    }
    if (!norm) return;
    sh[lane / 16].lanes[l] = acc;
    if (l == 0) sh[lane / 16].tail = tail;
  });
  if (!norm) return;
  par.run([&](uint32_t lane) {
    if (item0 + lane / 16 >= items || lane % 16 != 0) return;
    MixInRowsShared& m = sh[lane / 16];
    m.r = ds::rms_factor(unit_reduce(m.lanes, m.tail), n, p.eps);
  });
  par.run([&](uint32_t lane) {
    const uint64_t item = item0 + lane / 16;
    if (item >= items) return;
    const uint32_t l = lane % 16;
    const uint32_t row = static_cast<uint32_t>(item / p.streams);
    const uint64_t w0 = static_cast<uint64_t>(item % p.streams) * n;
    const uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + w0;
    uint16_t* hn = p.hn + static_cast<uint64_t>(row) * p.hn_stride + w0;
    const float r = sh[lane / 16].r;
    const uint32_t mine = full / 16 + (l == 0 ? n - full : 0);
    for (uint32_t k = 0; k < mine; ++k) {
      const uint32_t i = mix_rows_element(k, l, full);
      hn[i] = store(ds::rms_element(value(h[i]), r, p.norm[w0 + i]));
    }
  });
}

// ---- the combine and norm a block a row, eight elements a thread
// (`eidola_qwen4_mix_in_vec`, and `eidola_qwen4_moe_finalize_vec` in `qwen4_moe.cuh`) ----
//
// Thread `t` of `kVecThreads` takes the 8-element pieces `t, t + kVecThreads, …` of a
// row, each access to a row 16 bytes wide where the row's arrays allow it
// (`VecRow::wide`), else element by element with the same values. The block output's
// pieces are computed once a row and kept, as BF16 bits, in shared memory. The streams
// go through in groups of `kVecGroup`: the combine into `h`, each new row staged; 16
// lanes a stream summing the squares in the pinned order (`unit_lane`'s and
// `unit_tail`'s order) with their loads a batch ahead; then each thread takes every
// stream's factor (`unit_reduce`, `ds::rms_factor`) and writes its pieces' norm.
// The production forms share each factor; the retained form recomputes it in
// each thread. No phase reads global memory a phase wrote.

constexpr uint32_t kVecThreads = 256;
constexpr uint32_t kVecPiece = 8;
// Streams staged at once, and a staged row's length: 32 past the widest row, so
// that a group's two streams in a warp read distinct banks.
constexpr uint32_t kVecGroup = 4;
static_assert(kVecGroup * 16 + kVecGroup <= kVecThreads, "a thread a lane and a tail");
// A lane's squares loaded ahead of its adds.
constexpr uint32_t kVecLaneBatch = 16;

template <uint32_t kHidden = QW4_HIDDEN_MAX>
struct VecSharedShape {
  alignas(16) uint16_t y[kHidden];
  alignas(16) uint16_t x[kVecGroup][kHidden + 32];
  float lanes[kVecGroup][16];
  float tail[kVecGroup];
  float factor[kVecGroup];
};
using VecShared = VecSharedShape<>;

// A row's streams, stream `s` at `h + s · n` (and `hn + s · n`).
struct VecRow {
  uint16_t* h;
  const float* norm;  // [streams · n], with `hn`
  uint16_t* hn;       // or null
  uint32_t streams;
  uint32_t n;
  float eps;
  bool combine;  // whether the block output is added (else `h` is only read)
  bool wide;     // whether every piece is whole and every access 16-byte aligned
};

DS_FN bool vec_aligned(const void* a) { return (reinterpret_cast<uintptr_t>(a) & 15u) == 0; }

// The piece at `p` of `valid` elements (zeros past them).
DS_FN qwk::Bf16x8 vec_load(const uint16_t* p, uint32_t valid, bool wide) {
  if (wide) return qwk::load8(p);
  qwk::Bf16x8 v{{0u, 0u, 0u, 0u}};
  for (uint32_t e = 0; e < valid; ++e) qwk::set8(v, e, p[e]);
  return v;
}
DS_FN void vec_store(uint16_t* p, const qwk::Bf16x8& v, uint32_t valid, bool wide) {
  if (wide) {
    qwk::store8(p, v);
    return;
  }
  for (uint32_t e = 0; e < valid; ++e) p[e] = qwk::elem8(v, e);
}
DS_FN qwk::F32x8 vec_load_f(const float* p, uint32_t valid, bool wide) {
  if (wide) return qwk::load8f(p);
  qwk::F32x8 v;
  for (uint32_t e = 0; e < kVecPiece; ++e) v.f[e] = e < valid ? p[e] : 0.0f;
  return v;
}

// Lane `l`'s sum of squares of a staged row of `n`: `unit_lane`'s order.
DS_FN float vec_lane(const uint16_t* row, uint32_t n, uint32_t l) {
  float acc = 0.0f;
  const uint32_t chunks = n / 16;
  for (uint32_t c0 = 0; c0 < chunks; c0 += kVecLaneBatch) {
    float v[kVecLaneBatch];
    for (uint32_t b = 0; b < kVecLaneBatch; ++b) {
      v[b] = value(row[16 * ds::min_u32(c0 + b, chunks - 1) + l]);
    }
    for (uint32_t b = 0; b < kVecLaneBatch; ++b) {
      if (c0 + b < chunks) acc = acc + v[b] * v[b];
    }
  }
  return acc;
}

// The combine and norm of row `r` with `beta(s)` the stream weights and
// `piece(e0, valid)` the block output's piece at element `e0` (BF16 bits), called once
// a piece, in the first group's combine, when `r.combine`.
template <bool kSharedFactor = false, uint32_t kThreads = kVecThreads, class P, class Sh,
          class Beta, class Piece>
DS_DEV void vec_combine_norm(const VecRow& r, const P& par, Sh& sh, Beta beta, Piece piece) {
  const uint32_t n = r.n;
  constexpr uint32_t T = kThreads;
  constexpr uint32_t pieces = QW4_HIDDEN_MAX / (T * kVecPiece);
  for (uint32_t g0 = 0; g0 < r.streams; g0 += kVecGroup) {
    const uint32_t gs = ds::min_u32(kVecGroup, r.streams - g0);
    par.run([&](uint32_t t) {
      for (uint32_t q = 0; q < pieces; ++q) {
        const uint32_t e0 = (q * T + t) * kVecPiece;
        if (e0 >= n) break;
        const uint32_t valid = ds::min_u32(kVecPiece, n - e0);
        // Every stream's piece read before any is written.
        qwk::Bf16x8 hv[kVecGroup] = {};
        for (uint32_t j = 0; j < kVecGroup; ++j) {
          if (j < gs) hv[j] = vec_load(r.h + static_cast<uint64_t>(g0 + j) * n + e0, valid, r.wide);
        }
        if (r.combine) {
          qwk::Bf16x8 yv;
          if (g0 == 0) {
            yv = piece(e0, valid);
            qwk::store8(sh.y + e0, yv);
          } else {
            yv = qwk::load8(sh.y + e0);
          }
          for (uint32_t j = 0; j < kVecGroup; ++j) {
            if (j >= gs) continue;
            const float b = beta(g0 + j);
            for (uint32_t e = 0; e < valid; ++e) {
              const float x = value(qwk::elem8(hv[j], e));
              const float y = value(qwk::elem8(yv, e));
              qwk::set8(hv[j], e, store(round_bf16(x + round_bf16(y * b))));
            }
            vec_store(r.h + static_cast<uint64_t>(g0 + j) * n + e0, hv[j], valid, r.wide);
          }
        }
        if (r.hn == nullptr) continue;
        for (uint32_t j = 0; j < kVecGroup; ++j) {
          if (j < gs) qwk::store8(sh.x[j] + e0, hv[j]);
        }
      }
    });
    if (r.hn == nullptr) continue;
    par.run([&](uint32_t t) {
      if (t < 16 * gs) {
        sh.lanes[t / 16][t % 16] = vec_lane(sh.x[t / 16], n, t % 16);
      } else if (t >= 16 * kVecGroup && t < 16 * kVecGroup + gs) {
        const uint32_t j = t - 16 * kVecGroup;
        sh.tail[j] = unit_tail(sh.x[j], n, true);
      }
    });
    if (kSharedFactor) {
      // A stream's reduction and factor are identical for all its elements.
      // Compute them once, with the same tree and rounding, before the stores.
      par.run([&](uint32_t t) {
        if (t < gs) sh.factor[t] = ds::rms_factor(unit_reduce(sh.lanes[t], sh.tail[t]), n, r.eps);
      });
    }
    par.run([&](uint32_t t) {
      float rs[kVecGroup];
      for (uint32_t j = 0; j < kVecGroup; ++j) {
        rs[j] = j < gs ? (kSharedFactor ? sh.factor[j]
                          : ds::rms_factor(unit_reduce(sh.lanes[j], sh.tail[j]), n, r.eps)) : 0.0f;
      }
      for (uint32_t q = 0; q < pieces; ++q) {
        const uint32_t e0 = (q * T + t) * kVecPiece;
        if (e0 >= n) break;
        const uint32_t valid = ds::min_u32(kVecPiece, n - e0);
        for (uint32_t j = 0; j < kVecGroup; ++j) {
          if (j >= gs) continue;
          const uint64_t w0 = static_cast<uint64_t>(g0 + j) * n + e0;
          const qwk::Bf16x8 xv = qwk::load8(sh.x[j] + e0);
          const qwk::F32x8 wv = vec_load_f(r.norm + w0, valid, r.wide);
          qwk::Bf16x8 out{{0u, 0u, 0u, 0u}};
          for (uint32_t e = 0; e < valid; ++e) {
            qwk::set8(out, e, store(rms_element_bf16(value(qwk::elem8(xv, e)), rs[j], wv.f[e])));
          }
          vec_store(r.hn + w0, out, valid, r.wide);
        }
      }
    });
  }
}

// `mix_in_block`'s bits for every stream of row `row`, a block of `kVecThreads`: the
// block output's piece from BF16 rows or from the split partial sums, `kMixSplits`
// splits' pieces read at once and each element's sum in split order from the first,
// rounded once.
template <bool kSharedFactor = false, uint32_t kHidden = 0, uint32_t kStreams = 0,
          uint32_t kThreads = kVecThreads, class P, class Sh>
DS_DEV void mix_in_vec(const Qw4MixInParams& p, uint32_t row, const P& par, Sh& sh) {
  const uint32_t n = kHidden == 0 ? p.hidden : kHidden;
  const bool normed = p.hn != nullptr;
  VecRow r;
  r.h = p.h + static_cast<uint64_t>(row) * p.h_stride;
  r.norm = p.norm;
  r.hn = normed ? p.hn + static_cast<uint64_t>(row) * p.hn_stride : nullptr;
  r.streams = kStreams == 0 ? p.streams : kStreams;
  r.n = n;
  r.eps = p.eps;
  r.combine = p.source != QW4_MIX_NONE;
  const uint16_t* yrow =
      p.source == QW4_MIX_BF16 ? p.y + static_cast<uint64_t>(row) * p.y_stride : nullptr;
  const float* prow =
      p.source == QW4_MIX_PARTS ? p.y_parts + static_cast<uint64_t>(row) * n : nullptr;
  const uint64_t step = static_cast<uint64_t>(p.part_rows) * n;
  r.wide = n % kVecPiece == 0 && p.h_stride % kVecPiece == 0 && vec_aligned(p.h) &&
           (!normed || (p.hn_stride % kVecPiece == 0 && vec_aligned(p.hn) && vec_aligned(p.norm))) &&
           (p.source != QW4_MIX_BF16 || (p.y_stride % kVecPiece == 0 && vec_aligned(p.y))) &&
           (p.source != QW4_MIX_PARTS || vec_aligned(p.y_parts));
  const uint16_t* beta = r.combine ? p.beta + static_cast<uint64_t>(row) * p.beta_stride : nullptr;
  vec_combine_norm<kSharedFactor, kThreads>(
      r, par, sh, [&](uint32_t s) { return value(beta[s]); },
      [&](uint32_t e0, uint32_t valid) {
        if (yrow != nullptr) return vec_load(yrow + e0, valid, r.wide);
        float acc[kVecPiece] = {};
        for (uint32_t s0 = 0; s0 < p.splits; s0 += kMixSplits) {
          qwk::F32x8 v[kMixSplits];
          for (uint32_t j = 0; j < kMixSplits; ++j) {
            const uint32_t sp = ds::min_u32(s0 + j, p.splits - 1);
            v[j] = vec_load_f(prow + sp * step + e0, valid, r.wide);
          }
          for (uint32_t j = 0; j < kMixSplits; ++j) {
            if (s0 + j >= p.splits) continue;
            for (uint32_t e = 0; e < kVecPiece; ++e) acc[e] = s0 + j == 0 ? v[j].f[e] : acc[e] + v[j].f[e];
          }
        }
        qwk::Bf16x8 out{{0u, 0u, 0u, 0u}};
        for (uint32_t e = 0; e < valid; ++e) qwk::set8(out, e, store(round_bf16(acc[e])));
        return out;
      });
}

// ---- the mixer's bottleneck activations (`mix` steps 2 and 5) ----

// The stored bits of a column of `[a ‖ β]` from its input scaled, `q = bf16(v / S)`.
template <bool kFast>
DS_FN uint16_t mix_act_a(float q) {
  return store(silu_r<kFast>(q));
}
template <bool kFast>
DS_FN uint16_t mix_act_beta(float q) {
  return store(ds::bf16_round(2.0f * sigmoid_r<kFast>(q)));
}

// Column `bx · 256 + t` of `[a ‖ β]` for row `row`.
template <bool kFast>
DS_FN void mix_act_thread(const Qw4MixActParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t col = bx * kElementThreads + t;
  const uint32_t width = p.rank + p.inject;
  if (row >= p.rows || col >= width) return;
  float v;
  if (p.x != nullptr) {
    v = value(p.x[static_cast<uint64_t>(row) * p.x_stride + col]);
  } else {
    const uint64_t at = static_cast<uint64_t>(row) * width + col;
    const uint64_t step = static_cast<uint64_t>(p.part_rows) * width;
    float acc = p.parts[at];
    for (uint32_t s = 1; s < p.splits; ++s) acc = acc + p.parts[at + s * step];
    v = ds::bf16_round(acc);
  }
  const float q = ds::bf16_round(v / static_cast<float>(p.streams));
  if (col < p.rank) {
    p.a[static_cast<uint64_t>(row) * p.a_stride + col] = mix_act_a<kFast>(q);
  } else {
    p.beta[static_cast<uint64_t>(row) * p.beta_stride + (col - p.rank)] = mix_act_beta<kFast>(q);
  }
}

// Flatten all activation rows so a short beta tail shares blocks with the next
// row's bottleneck columns. Each element still uses the same scalar expression.
template <bool kFast>
DS_FN void mix_act_flat_thread(const Qw4MixActParams& p, uint32_t bx, uint32_t t) {
  const uint64_t item = static_cast<uint64_t>(bx) * kElementThreads + t;
  const uint32_t width = p.rank + p.inject;
  if (item >= static_cast<uint64_t>(p.rows) * width) return;
  const uint32_t row = static_cast<uint32_t>(item / width), col = item % width;
  mix_act_thread<kFast>(p, col / kElementThreads, row, col % kElementThreads);
}

// ---- the mixer's block input (`mix` steps 3 and 4) ----

// `ds::pinned_sum` of the streams' terms held in registers: the tail alone,
// after +0.
static_assert(QW4_STREAMS_MAX < 16, "the streams' sum is the pinned order's tail");
DS_FN float pinned_sum_streams(const float (&x)[QW4_STREAMS_MAX], uint32_t streams) {
  float tail = 0.0f;
  QW_UNROLL
  for (uint32_t s = 0; s < QW4_STREAMS_MAX; ++s) {
    if (s < streams) tail = tail + x[s];
  }
  return 0.0f + tail;
}

// The stored bits of an element of the block input from its streams' `u` and `Hn`.
template <bool kFast>
DS_FN uint16_t mix_out_element(const float (&u)[QW4_STREAMS_MAX], const float (&hn)[QW4_STREAMS_MAX],
                               uint32_t streams) {
  float terms[QW4_STREAMS_MAX];
  QW_UNROLL
  for (uint32_t s = 0; s < QW4_STREAMS_MAX; ++s) {
    const float m = sigmoid_r<kFast>(u[s]);
    terms[s] = ds::bf16_round(m * hn[s]);
  }
  return store(ds::bf16_round(pinned_sum_streams(terms, streams) / static_cast<float>(streams)));
}

// Element `bx · 256 + t` of row `row`'s block input.
template <bool kFast>
DS_FN void mix_out_thread(const Qw4MixOutParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t i = bx * kElementThreads + t;
  if (row >= p.rows || i >= p.hidden) return;
  float u[QW4_STREAMS_MAX];
  float hn[QW4_STREAMS_MAX];
  QW_UNROLL
  for (uint32_t s = 0; s < QW4_STREAMS_MAX; ++s) {
    const uint64_t at = static_cast<uint64_t>(s) * p.hidden + i;
    const bool live = s < p.streams;
    u[s] = live ? value(p.u[static_cast<uint64_t>(row) * p.u_stride + at]) : 0.0f;
    hn[s] = live ? value(p.hn[static_cast<uint64_t>(row) * p.hn_stride + at]) : 0.0f;
  }
  p.x[static_cast<uint64_t>(row) * p.x_stride + i] = mix_out_element<kFast>(u, hn, p.streams);
}

// Four-element pieces use an aligned eight-byte access; shorter tails retain
// scalar accesses. The element bits and their arithmetic do not change.
template <uint32_t kPiece>
DS_FN qwk::Bf16x8 mix_out_load(const uint16_t* p, uint32_t valid, bool wide) {
  if constexpr (kPiece == 4) {
    if (wide) {
      qwk::Bf16x8 v{{0u, 0u, 0u, 0u}};
#if defined(__CUDACC__)
      const uint2 words = *reinterpret_cast<const uint2*>(p);
      v.w[0] = words.x;
      v.w[1] = words.y;
#else
      std::memcpy(v.w, p, 8);
#endif
      return v;
    }
    return vec_load(p, valid, false);
  } else {
    return vec_load(p, valid, kPiece == kVecPiece && wide);
  }
}

template <uint32_t kPiece>
DS_FN void mix_out_store(uint16_t* p, const qwk::Bf16x8& v, uint32_t valid, bool wide) {
  if constexpr (kPiece == 4) {
    if (wide) {
#if defined(__CUDACC__)
      *reinterpret_cast<uint2*>(p) = make_uint2(v.w[0], v.w[1]);
#else
      std::memcpy(p, v.w, 8);
#endif
      return;
    }
    vec_store(p, v, valid, false);
  } else {
    vec_store(p, v, valid, kPiece == kVecPiece && wide);
  }
}

// Adjacent output elements per thread, with whole BF16 vectors loaded
// once per stream. The four-stream instantiation bounds register storage for
// the released model. Partial vectors use scalar accesses with the same bits.
template <bool kFast, uint32_t kStreams, uint32_t kPiece = kVecPiece>
DS_FN void mix_out_vec_thread(const Qw4MixOutParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  constexpr uint32_t S = kStreams == 0 ? QW4_STREAMS_MAX : kStreams;
  const uint32_t i = (bx * kElementThreads + t) * kPiece;
  if (row >= p.rows || i >= p.hidden) return;
  const uint32_t valid = ds::min_u32(kPiece, p.hidden - i);
  const uint16_t* u = p.u + static_cast<uint64_t>(row) * p.u_stride + i;
  const uint16_t* hn = p.hn + static_cast<uint64_t>(row) * p.hn_stride + i;
  uint16_t* x = p.x + static_cast<uint64_t>(row) * p.x_stride + i;
  const uintptr_t alignment = (reinterpret_cast<uintptr_t>(u) |
                               reinterpret_cast<uintptr_t>(hn) |
                               reinterpret_cast<uintptr_t>(x));
  const bool wide = valid == kPiece && p.hidden % kPiece == 0 &&
                    (alignment & (2 * kPiece - 1)) == 0;
  qwk::Bf16x8 uv[S] = {}, hv[S] = {};
  QW_UNROLL
  for (uint32_t s = 0; s < S; ++s) {
    if (kStreams != 0 || s < p.streams) {
      uv[s] = mix_out_load<kPiece>(u + s * p.hidden, valid, wide);
      hv[s] = mix_out_load<kPiece>(hn + s * p.hidden, valid, wide);
    }
  }
  qwk::Bf16x8 out{{0u, 0u, 0u, 0u}};
  QW_UNROLL
  for (uint32_t e = 0; e < kPiece; ++e) {
    if (e >= valid) continue;
    float terms[QW4_STREAMS_MAX] = {};
    QW_UNROLL
    for (uint32_t s = 0; s < S; ++s) {
      const float m = sigmoid_r<kFast>(value(qwk::elem8(uv[s], e)));
      terms[s] = ds::bf16_round(m * value(qwk::elem8(hv[s], e)));
    }
    qwk::set8(out, e, store(ds::bf16_round(pinned_sum_streams(terms, p.streams) /
                                         static_cast<float>(p.streams))));
  }
  mix_out_store<kPiece>(x, out, valid, wide);
}

// ---- the mixer's up projection between its activations and its block input
// (`qwen4_skinny.cu`'s `eidola_qwen4_skinny_mixer`) ----
//
// A block of four warps computes all of `a` for its GEMM (block 0 β as well),
// then each warp 16 rows of `W_up` against it, its tile: `E = 16 / S` elements
// of every stream (`S` the stream count), stream `j / E`'s element `T · E + j % E`
// as row `j` of tile `T`; rows past `E · S` repeat the tile's first and are
// never stored. A thread takes columns `t` and `t + 128` of a row of `[a ‖ β]`,
// the partial sums of a split down projection for both read at once.

constexpr uint32_t kMixerWarps = 4;
constexpr uint32_t kMixerThreads = kMixerWarps * kWarp;
constexpr uint32_t kMixerTile = 16;    // rows of W_up a warp takes
constexpr uint32_t kMixerRows = 8;     // rows of the launch, at most
constexpr uint32_t kMixerCols = 2;     // columns of a row of `[a ‖ β]` a thread takes at once
constexpr uint32_t kMixerSplits = 16;  // partial sums of a column read at once
constexpr uint32_t kMixerSpan = kMixerThreads * kMixerCols;

DS_FN uint32_t mixer_elements(const Qw4MixerUpParams& p) { return kMixerTile / p.out.streams; }

// The row of `W_up` tile `tile` takes as its row `j`.
DS_FN uint32_t mixer_up_row(const Qw4MixerUpParams& p, uint32_t tile, uint32_t j) {
  const uint32_t e = mixer_elements(p);
  const uint32_t jj = j < e * p.out.streams ? j : 0;
  return (jj / e) * p.out.hidden + ds::min_u32(tile * e + jj % e, p.out.hidden - 1);
}

// Columns `c0 + 128 m` (m < 2) of row `row`'s `[a ‖ β]` within its width, as
// `mix_act_thread` writes them: `emit(col, bits)` for each, in column order.
template <class Emit>
DS_DEV void mixer_act_cols(const Qw4MixActParams& p, uint32_t row, uint32_t c0, Emit emit) {
  const uint32_t width = p.rank + p.inject;
  // Column `m`'s, and whether it is one.
  uint32_t col[kMixerCols];
  bool live[kMixerCols];
  QW_UNROLL
  for (uint32_t m = 0; m < kMixerCols; ++m) {
    col[m] = c0 + kMixerThreads * m;
    live[m] = col[m] < width;
  }
  float v[kMixerCols];
  if (p.x != nullptr) {
    const uint16_t* x = p.x + static_cast<uint64_t>(row) * p.x_stride;
    QW_UNROLL
    for (uint32_t m = 0; m < kMixerCols; ++m) v[m] = live[m] ? value(x[col[m]]) : 0.0f;
  } else {
    const float* y0 = p.parts + static_cast<uint64_t>(row) * width;
    const uint64_t step = static_cast<uint64_t>(p.part_rows) * width;
    for (uint32_t s0 = 0; s0 < p.splits; s0 += kMixerSplits) {
      float y[kMixerSplits][kMixerCols];
      QW_UNROLL
      for (uint32_t j = 0; j < kMixerSplits; ++j) {
        const bool split = s0 + j < p.splits;
        const float* yj = y0 + (s0 + j) * step;
        QW_UNROLL
        for (uint32_t m = 0; m < kMixerCols; ++m) y[j][m] = split && live[m] ? yj[col[m]] : 0.0f;
      }
      QW_UNROLL
      for (uint32_t j = 0; j < kMixerSplits; ++j) {
        if (s0 + j >= p.splits) continue;
        QW_UNROLL
        for (uint32_t m = 0; m < kMixerCols; ++m) v[m] = s0 + j == 0 ? y[j][m] : v[m] + y[j][m];
      }
    }
    QW_UNROLL
    for (uint32_t m = 0; m < kMixerCols; ++m) v[m] = ds::bf16_round(v[m]);
  }
  QW_UNROLL
  for (uint32_t m = 0; m < kMixerCols; ++m) {
    const float q = ds::bf16_round(v[m] / static_cast<float>(p.streams));
    if (live[m]) emit(col[m], col[m] < p.rank ? mix_act_a<true>(q) : mix_act_beta<true>(q));
  }
}

// Block 0's β of row `row`: thread `t`'s columns of it, `t + 128 m` and on.
DS_DEV void mixer_beta(const Qw4MixActParams& p, uint32_t row, uint32_t t) {
  uint16_t* beta = p.beta + static_cast<uint64_t>(row) * p.beta_stride;
  for (uint32_t c0 = t; c0 < p.inject; c0 += kMixerSpan) {
    mixer_act_cols(p, row, p.rank + c0, [&](uint32_t c, uint16_t b) { beta[c - p.rank] = b; });
  }
}

// Output `o` of tile `tile`: element `tile · E + o % E` of row `o / E`; false
// past the rows or the hidden width.
DS_FN bool mixer_output(const Qw4MixerUpParams& p, uint32_t tile, uint32_t o, uint32_t& row,
                        uint32_t& i) {
  const uint32_t e = mixer_elements(p);
  row = o / e;
  i = tile * e + o % e;
  return row < p.out.rows && i < p.out.hidden;
}

// The streams' `Hn` element `i` of row `row`.
DS_FN void mixer_hn(const Qw4MixerUpParams& p, uint32_t row, uint32_t i,
                    float (&hn)[QW4_STREAMS_MAX]) {
  QW_UNROLL
  for (uint32_t s = 0; s < QW4_STREAMS_MAX; ++s) {
    hn[s] = s < p.out.streams ? value(p.out.hn[static_cast<uint64_t>(row) * p.out.hn_stride +
                                               static_cast<uint64_t>(s) * p.out.hidden + i])
                              : 0.0f;
  }
}

// Output `o`'s block input from its tile's `u` (`u[j][r]`, the tile's row `j` of
// `W_up` against row `r`) and its `Hn`.
DS_FN void mixer_store(const Qw4MixerUpParams& p, uint32_t o, uint32_t row, uint32_t i,
                       const uint16_t (&u)[kMixerTile][kMixerRows],
                       const float (&hn)[QW4_STREAMS_MAX]) {
  const uint32_t e = mixer_elements(p);
  float us[QW4_STREAMS_MAX];
  QW_UNROLL
  for (uint32_t s = 0; s < QW4_STREAMS_MAX; ++s) {
    us[s] = s < p.out.streams ? value(u[s * e + o % e][row]) : 0.0f;
  }
  p.out.x[static_cast<uint64_t>(row) * p.out.x_stride + i] =
      mix_out_element<true>(us, hn, p.out.streams);
}

// ---- the DeltaNet's gated norm with a sigmoid gate (`deltanet::gated_norm_with`) ----

// `qwk::dn_norm_item` with `σ(z)` in place of `silu(z)`: a warp a (row, head),
// the head's outputs staged in shared memory, the 16 serial lanes reading
// them there.
template <bool kFast>
DS_FN uint16_t dn_norm_value(float o, float r, float w, uint16_t zb) {
  const float n = ds::bf16_round(w * ds::bf16_round(o * r));
  return store(mul_sigmoid_r<kFast>(n, value(zb)));
}

template <bool kFast, class P>
DS_DEV void dn_norm_item(const QwDnNormParams& p, uint32_t row, uint32_t h, const P& par,
                         qwk::DnNormShared& sh) {
  const uint32_t vd = p.v_dim;
  const uint64_t head = (static_cast<uint64_t>(row) * p.v_heads + h) * vd;
  const float* o = p.o + head;
  const uint16_t* z = p.z + static_cast<uint64_t>(row) * p.z_stride + h * vd;
  uint16_t* out = p.out + head;
  const uint32_t full = vd & ~15u;
  constexpr uint32_t kPer = qwk::kDnNormMax / kWarp;
  par.run([&](uint32_t l) {
    float v[kPer];
    QW_UNROLL
    for (uint32_t c = 0; c < kPer; ++c) v[c] = l + c * kWarp < vd ? o[l + c * kWarp] : 0.0f;
    QW_UNROLL
    for (uint32_t c = 0; c < kPer; ++c) {
      if (l + c * kWarp < vd) sh.o[l + c * kWarp] = v[c];
    }
  });
  par.run([&](uint32_t l) {
    if (l < 16) {
      float acc = 0.0f;
      for (uint32_t i = l; i < full; i += 16) acc = acc + sh.o[i] * sh.o[i];
      sh.lanes[l] = acc;
    }
  });
  par.run([&](uint32_t l) {
    if (l == 0) {
      float tail = 0.0f;
      for (uint32_t i = full; i < vd; ++i) tail = tail + sh.o[i] * sh.o[i];
      sh.r = ds::rms_factor(unit_reduce(sh.lanes, tail), vd, p.eps);
    }
  });
  par.run([&](uint32_t l) {
    const float r = sh.r;
    float w[kPer];
    uint16_t zb[kPer];
    QW_UNROLL
    for (uint32_t c = 0; c < kPer; ++c) {
      const uint32_t i = l + c * kWarp;
      w[c] = i < vd ? p.weight[i] : 0.0f;
      zb[c] = i < vd ? z[i] : uint16_t{0};
    }
    QW_UNROLL
    for (uint32_t c = 0; c < kPer; ++c) {
      const uint32_t i = l + c * kWarp;
      if (i < vd) out[i] = dn_norm_value<kFast>(sh.o[i], r, w[c], zb[c]);
    }
  });
}

// ---- the DeltaNet's gate parameters (`deltanet::gates`' `exp32(A_log)`) ----

DS_FN void dn_widen_thread(const Qw4DnWidenParams& p, uint32_t bx, uint32_t t) {
  const uint32_t h = bx * kBlockThreads + t;
  if (h >= p.heads) return;
  p.exp_a_log[h] = ds::exp32(value(p.a_log[h]));
  p.dt_bias_f32[h] = value(p.dt_bias[h]);
}

}  // namespace q4k
