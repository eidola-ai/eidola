// The Muse Glimmer 1.5 kernels' bodies: one source for the device and for the
// host check (`eidola-engine-cuda`'s `oracle/muse_launch_host.cc`). Every one is
// bit-identical to the function of `eidola-engine-model`'s `src/muse/` (or
// `eidola-engine-cpu`'s `src/muse/selector.rs`) that `muse_abi.cuh` names for
// it, written from `ds_numeric.cuh`, `muse_numeric.cuh` and IEEE `+ - * /` in the
// reference's order; the `exact` profile fuses and reorders nothing.
//
// A norm that stands alone, or only adds before it, is Qwen's kernel
// (`eidola_qwen_norm`), which is the same arithmetic.
//
// A thread computes a whole unit (`<kernel>_thread`), or a block or warp
// cooperates through phases (`ds::Par`, `qwk::WarpPar`).
#pragma once

#include "muse_abi.cuh"
#include "muse_numeric.cuh"
#include "qwen_ops.cuh"

namespace muk {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kHeadWarps = kThreads / qwk::kWarp;

// Where the GEMM's scale layout keeps block `b` of row `r`, for `k` columns:
// 512 bytes hold 128 rows by four blocks, and those chunks run along K first.
DS_FN uint64_t scale_at(uint32_t r, uint32_t b, uint32_t k) {
  const uint64_t chunk = static_cast<uint64_t>(r / 128) * (k / 64) + b / 4;
  return chunk * 512 + 16 * (r % 32) + 4 * (r % 128 / 32) + b % 4;
}

// ---- the MLP input's quantiser ----

// The codes of 16 elements, two words, and their scale's code. This and `quant_thread` are
// the reference form; the kernel runs `muse_fused.cuh`'s, which the host check holds to it.
DS_FN uint32_t quantise(const float* v, float gain, float back, uint32_t* w) {
  float amax = 0.0f;
  QW_UNROLL
  for (uint32_t j = 0; j < MU_BLOCK; ++j) {
    const float a = ds::abs32(v[j]);
    amax = a > amax ? a : amax;  // a NaN is passed over
  }
  const Scale s = e4m3_scale(gain * (amax * ds::f32_from_bits(ds::kInv6Bits)));
  const float m = s.value != 0.0f ? 1.0f / (s.value * back) : 0.0f;
  uint32_t lo = 0, hi = 0;
  QW_UNROLL
  for (uint32_t j = 0; j < 8; ++j) {
    lo |= e2m1_code(v[j] * m) << (4 * j);
    hi |= e2m1_code(v[j + 8] * m) << (4 * j);
  }
  w[0] = lo, w[1] = hi;
  return s.code;
}
DS_FN void store_codes(uint8_t* at, const uint32_t* w) {
#if defined(__CUDACC__)
  *reinterpret_cast<uint2*>(at) = make_uint2(w[0], w[1]);
#else
  std::memcpy(at, w, 8);
#endif
}

// One block of a row.
DS_FN void quant_thread(const MuQuantParams& p, uint32_t item) {
  const uint32_t blocks = p.k / MU_BLOCK;
  const uint32_t row = item / blocks, b = item % blocks;
  if (row >= p.rows) return;
  const uint64_t at = static_cast<uint64_t>(row) * p.x_stride + b * MU_BLOCK;
  const qwk::Bf16x8 x[2] = {qwk::load8(p.x + at), qwk::load8(p.x + at + 8)};
  float v[MU_BLOCK];
  QW_UNROLL
  for (uint32_t j = 0; j < MU_BLOCK; ++j) v[j] = ds::bf16_value(qwk::elem8(x[j / 8], j % 8));
  if (p.gate != nullptr) {
    const qwk::Bf16x8 g[2] = {qwk::load8(p.gate + at), qwk::load8(p.gate + at + 8)};
    QW_UNROLL
    for (uint32_t j = 0; j < MU_BLOCK; j += 2) {
      const uint32_t gs = g[j / 8].w[j % 8 / 2];
      const uint32_t s = bf16x2(silu(low(gs)), silu(high(gs)));
      const uint32_t y = bf16x2(low(s) * v[j], high(s) * v[j + 1]);
      v[j] = low(y), v[j + 1] = high(y);
    }
  }
  uint32_t w[2];
  const uint32_t code = quantise(v, p.gain, p.back, w);
  store_codes(p.codes + static_cast<uint64_t>(row) * (p.k / 2) + b * (MU_BLOCK / 2), w);
  p.scales[scale_at(row, b, p.k)] = static_cast<uint8_t>(code);
}

// ---- the gates ----

// Eight elements of a row: `bf16(a · bf16(sigmoid(g)))`, or with silu.
DS_FN void gate_thread(const MuGateParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t q = bx * kThreads + t;
  if (row >= p.rows || q >= p.width / 8) return;
  const qwk::Bf16x8 a = qwk::load8(p.a + static_cast<uint64_t>(row) * p.a_stride + 8 * q);
  const qwk::Bf16x8 g = qwk::load8(p.g + static_cast<uint64_t>(row) * p.g_stride + 8 * q);
  qwk::Bf16x8 o;
  QW_UNROLL
  for (uint32_t e = 0; e < 4; ++e) {
    const float x = low(g.w[e]), y = high(g.w[e]);
    const uint32_t s = p.silu != 0 ? bf16x2(silu(x), silu(y)) : bf16x2(sigmoid(x), sigmoid(y));
    o.w[e] = bf16x2(low(a.w[e]) * low(s), high(a.w[e]) * high(s));
  }
  qwk::store8(p.out + static_cast<uint64_t>(row) * p.out_stride + 8 * q, o);
}

// ---- a layer's output normed, added to the stream, and the stream normed ----

constexpr uint32_t kNormsWidth = 6656;              // the widest row
constexpr uint32_t kNormsVecs = kNormsWidth / 8;    // its vectors of eight
constexpr uint32_t kNormsEach = (kNormsVecs + kThreads - 1) / kThreads;
static_assert(kNormsVecs == 832 && kNormsEach == 4, "a thread's loads are one batch");

struct QW_ALIGN16 NormsShared {
  uint16_t x[kNormsWidth];
  uint16_t h[kNormsWidth];
  float w[kNormsWidth];  // the weight of the norm at hand
  float lanes[16];
  float r;
};

// The form for few rows, a row a block, and the reference of the one for many (`norms_rows`,
// `muse_fused.cuh`), which the host check holds to it. Each norm's sum runs on 16 lanes, one after another
// in the model crate's order; the threads past the first warp bring that norm's weight to
// shared memory meanwhile.
template <class P>
DS_FN void norms_block(const MuNormsParams& p, uint32_t row, const P& par, NormsShared& sh) {
  if (row >= p.rows) return;
  const uint32_t n = p.n, nv = n / 8;
  const uint64_t at = static_cast<uint64_t>(row) * n;
  par.run([&](uint32_t t) {
    qwk::Bf16x8 x[kNormsEach], h[kNormsEach];
    QW_UNROLL
    for (uint32_t c = 0; c < kNormsEach; ++c) {
      const uint32_t q = t + c * kThreads;
      if (q >= nv) continue;
      x[c] = qwk::load8(p.x + at + 8 * q);
      h[c] = qwk::load8(p.h + at + 8 * q);
    }
    QW_UNROLL
    for (uint32_t c = 0; c < kNormsEach; ++c) {
      const uint32_t q = t + c * kThreads;
      if (q >= nv) continue;
      qwk::store8(sh.x + 8 * q, x[c]);
      qwk::store8(sh.h + 8 * q, h[c]);
    }
  });
  // `sh.r` and `sh.w` for the values in `of` under `weight`.
  auto factor = [&](const uint16_t* of, const float* weight, float eps) {
    par.run([&](uint32_t t) {
      if (t < 16) {
        float acc = 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll 8
#endif
        for (uint32_t i = t; i < n; i += 16) {
          const float v = ds::bf16_value(of[i]);
          acc = acc + v * v;
        }
        sh.lanes[t] = acc;
        return;
      }
      if (t < qwk::kWarp) return;
      constexpr uint32_t loaders = kThreads - qwk::kWarp;
      static_assert(kNormsVecs <= 4 * loaders, "a loader's loads are one batch");
      qwk::F32x8 w[4];
      QW_UNROLL
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t q = t - qwk::kWarp + c * loaders;
        if (q < nv) w[c] = qwk::load8f(weight + 8 * q);
      }
      QW_UNROLL
      for (uint32_t c = 0; c < 4; ++c) {
        const uint32_t q = t - qwk::kWarp + c * loaders;
        if (q < nv) qwk::store8f(sh.w + 8 * q, w[c]);
      }
    });
    par.run([&](uint32_t t) {
      if (t != 0) return;
      float acc[16];
      for (int j = 0; j < 16; ++j) acc[j] = sh.lanes[j];
      sh.r = ds::rms_factor(ds::pinned_reduce(acc, 0.0f), n, eps);
    });
  };
  factor(sh.x, p.x_weight, p.x_eps);
  par.run([&](uint32_t t) {
    const float r = sh.r;
    for (uint32_t q = t; q < nv; q += kThreads) {
      const qwk::Bf16x8 x = qwk::load8(sh.x + 8 * q);
      const qwk::F32x8 w = qwk::load8f(sh.w + 8 * q);
      qwk::Bf16x8 h = qwk::load8(sh.h + 8 * q);
      QW_UNROLL
      for (uint32_t e = 0; e < 4; ++e) {
        const uint32_t y = bf16x2(w.f[2 * e] * (low(x.w[e]) * r), w.f[2 * e + 1] * (high(x.w[e]) * r));
        h.w[e] = bf16x2(low(h.w[e]) + low(y), high(h.w[e]) + high(y));
      }
      qwk::store8(sh.h + 8 * q, h);
      qwk::store8(p.h + at + 8 * q, h);
    }
  });
  factor(sh.h, p.h_weight, p.h_eps);
  // Elements `8q .. 8q + 8` of the stream's norm.
  auto normed = [&](uint32_t q, float r) {
    const qwk::Bf16x8 h = qwk::load8(sh.h + 8 * q);
    const qwk::F32x8 w = qwk::load8f(sh.w + 8 * q);
    qwk::Bf16x8 o;
    QW_UNROLL
    for (uint32_t e = 0; e < 4; ++e) {
      o.w[e] = bf16x2(w.f[2 * e] * (low(h.w[e]) * r), w.f[2 * e + 1] * (high(h.w[e]) * r));
    }
    return o;
  };
  par.run([&](uint32_t t) {
    const float r = sh.r;
    if (p.codes == nullptr) {
      for (uint32_t q = t; q < nv; q += kThreads) qwk::store8(p.out + at + 8 * q, normed(q, r));
      return;
    }
    for (uint32_t b = t; b < n / MU_BLOCK; b += kThreads) {
      const qwk::Bf16x8 o[2] = {normed(2 * b, r), normed(2 * b + 1, r)};
      float v[MU_BLOCK];
      QW_UNROLL
      for (uint32_t j = 0; j < MU_BLOCK; ++j) v[j] = ds::bf16_value(qwk::elem8(o[j / 8], j % 8));
      uint32_t w[2];
      const uint32_t code = quantise(v, p.gain, p.back, w);
      store_codes(p.codes + at / 2 + b * (MU_BLOCK / 2), w);
      p.scales[scale_at(row, b, n)] = static_cast<uint8_t>(code);
    }
  });
}

// ---- the exact attention ----

// Qwen's body, each row over its own range of keys.
template <class P>
DS_FN void attn_block(const MuAttnParams& p, uint32_t row, uint32_t head, const P& par,
                      qwk::AttnShared& sh) {
  QwAttnParams a = p.all;
  a.key_first = p.first[row];
  qwk::attn_block(a, row, head, par, sh);
}

// ---- query and key heads ----

// Four BF16 values an 8-byte access moves.
struct Bf16x4 {
  uint32_t w[2];
};
DS_FN Bf16x4 load4(const uint16_t* p) {
#if defined(__CUDACC__)
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return Bf16x4{{u.x, u.y}};
#else
  Bf16x4 v;
  std::memcpy(v.w, p, sizeof v.w);
  return v;
#endif
}
DS_FN void store4(uint16_t* p, const Bf16x4& v) {
#if defined(__CUDACC__)
  *reinterpret_cast<uint2*>(p) = make_uint2(v.w[0], v.w[1]);
#else
  std::memcpy(p, v.w, sizeof v.w);
#endif
}

struct QW_ALIGN16 HeadShared {
  uint16_t x[MU_HEAD];
  float lanes[16];
  float r;
};

// Head `item` of the launch, rows first, by one warp: a lane four elements side by side.
template <class P>
DS_FN void head_item(const MuHeadsParams& p, uint32_t row, uint32_t head, const P& par,
                     HeadShared& sh) {
  static_assert(MU_HEAD == 4 * qwk::kWarp, "a lane takes four elements");
  const uint16_t* x = p.x + static_cast<uint64_t>(row) * p.x_stride + head * MU_HEAD;
  uint16_t* out = p.out + static_cast<uint64_t>(row) * p.out_stride + head * MU_HEAD;
  par.run([&](uint32_t l) { store4(sh.x + 4 * l, load4(x + 4 * l)); });
  par.run([&](uint32_t l) {
    if (l >= 16) return;
    float acc = 0.0f;
    QW_UNROLL
    for (uint32_t i = l; i < MU_HEAD; i += 16) {
      const float v = ds::bf16_value(sh.x[i]);
      acc = acc + v * v;
    }
    sh.lanes[l] = acc;
  });
  par.run([&](uint32_t l) {
    if (l != 0) return;
    float acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = sh.lanes[j];
    sh.r = ds::rms_factor(ds::pinned_reduce(acc, 0.0f), MU_HEAD, p.eps);
  });
  const bool rotates = p.cos != nullptr;
  par.run([&](uint32_t l) {
    const float r = sh.r;
    Bf16x4 v = load4(sh.x + 4 * l);
    QW_UNROLL
    for (uint32_t i = 0; i < 2; ++i) {
      float a = low(v.w[i]) * r, b = high(v.w[i]) * r;
      if (p.weight != nullptr) {
        a = p.weight[4 * l + 2 * i] * a, b = p.weight[4 * l + 2 * i + 1] * b;
      }
      v.w[i] = bf16x2(a, b);
      if (p.scale != 0.0f) v.w[i] = bf16x2(low(v.w[i]) * p.scale, high(v.w[i]) * p.scale);
    }
    if (rotates) {
      store4(sh.x + 4 * l, v);
    } else {
      store4(out + 4 * l, v);
    }
  });
  if (!rotates) return;
  par.run([&](uint32_t l) {
    constexpr uint32_t half = qwk::kWarp / 2;  // lanes a half of the head has
    const uint64_t at = static_cast<uint64_t>(p.positions[row]) * (MU_HEAD / 2) + 4 * (l % half);
    const Bf16x4 cos = load4(p.cos + at), sin = load4(p.sin + at);
    const Bf16x4 v = load4(sh.x + 4 * l), other = load4(sh.x + 4 * (l ^ half));
    Bf16x4 o;
    QW_UNROLL
    for (uint32_t i = 0; i < 2; ++i) {
      // The first half turns against the second's negation.
      const uint32_t rot = other.w[i] ^ (l < half ? 0x80008000u : 0u);
      const uint32_t c = bf16x2(low(v.w[i]) * low(cos.w[i]), high(v.w[i]) * high(cos.w[i]));
      const uint32_t s = bf16x2(low(rot) * low(sin.w[i]), high(rot) * high(sin.w[i]));
      o.w[i] = bf16x2(low(c) + low(s), high(c) + high(s));
    }
    store4(out + 4 * l, o);
  });
}

// ---- the logits' soft cap ----

// Eight logits a thread: `bf16(bf16(tanh(bf16(bf16(l · multiplier) / cap))) · cap)`.
DS_FN void cap_thread(const MuCapParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t q = bx * kThreads + t;
  if (row >= p.rows || q >= p.n / 8) return;
  uint16_t* at = p.logits + static_cast<uint64_t>(row) * p.stride + 8 * q;
  qwk::Bf16x8 v = qwk::load8(at);
  QW_UNROLL
  for (uint32_t e = 0; e < 4; ++e) {
    uint32_t l = bf16x2(low(v.w[e]) * p.multiplier, high(v.w[e]) * p.multiplier);
    l = bf16x2(low(l) / p.cap, high(l) / p.cap);
    l = bf16x2(tanh(low(l)), tanh(high(l)));
    v.w[e] = bf16x2(low(l) * p.cap, high(l) * p.cap);
  }
  qwk::store8(at, v);
}

// ---- the drafter's convolution ----

DS_FN void conv_thread(const MuConvParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t ch = bx * kThreads + t;
  if (row >= p.rows || ch >= p.width) return;
  const uint32_t of = row % p.block;
  const uint32_t group = ch / (p.width / p.groups);
  const uint16_t* c = p.coefficients + static_cast<uint64_t>(row) * (2 * p.taps * p.groups);
  float acc = 0.0f;
  for (uint32_t tap = 0; tap < p.taps && tap <= of; ++tap) {
    const uint32_t k = p.side * p.taps + tap;
    const float delta = ds::bf16_value(c[k * p.groups + group]);
    const float x = ds::bf16_value(p.x[static_cast<uint64_t>(row - tap) * p.width + ch]);
    const float term = (p.base[static_cast<uint64_t>(k) * p.width + ch] + delta) * x;
    acc = tap == 0 ? term : acc + term;
  }
  p.out[static_cast<uint64_t>(row) * p.width + ch] = ds::bf16_store(ds::bf16_round(acc));
}

// ---- the drafter's candidates ----

// A candidate as one number, larger better: its score's rank key over its id's
// complement. No candidate is 0.
DS_FN uint64_t candidate(float score, uint32_t id) {
  return static_cast<uint64_t>(ds::topk_key(score)) << 32 | (0xffffffffu - id);
}

// Puts `v` into a list of `MU_TOP`, best first, dropping its last.
DS_FN void insert(uint64_t* best, uint64_t v) {
  if (v <= best[MU_TOP - 1]) return;
  uint32_t i = MU_TOP - 1;
  for (; i > 0 && best[i - 1] < v; --i) best[i] = best[i - 1];
  best[i] = v;
}

constexpr uint32_t kTopBatch = 8;  // vectors a thread loads before it reads any

struct TopShared {
  uint64_t best[kThreads][MU_TOP];
  uint64_t first[kThreads];  // the best candidate of each share, 0 for an empty one
  uint32_t share[MU_TOP];    // the shares that hold the best of those
  uint64_t least;            // the last of them, a bound on the row's candidates
};

// A row a block, its vectors of eight dealt to the threads in turn: a thread's are its
// share. Each finds the best of its share. Under the total order a candidate of the row
// is no worse than the sixteenth of those, so the sixteen shares they came from hold all
// of them: those are read again, by all threads together, for what the bound lets
// through. In each thread's list that is rarely more than one or two, and lists are then
// merged by pairs. The order is total, so the shares do not show in the result.
template <class P>
DS_FN void top_block(const MuTopParams& p, uint32_t row, const P& par, TopShared& sh) {
  if (row >= p.rows) return;
  const uint16_t* logits = p.logits + static_cast<uint64_t>(row) * p.stride;
  const uint32_t n = p.n, nv = (n + 7) / 8;
  par.run([&](uint32_t t) {
    if (t == 0) sh.least = 0;
    // A NaN ranks as -inf: neither is above it, and the first of the share stands.
    float best = ds::f32_from_bits(0xff800000u);
    uint32_t id = 8 * t;
    for (uint32_t from = t; from < nv; from += kTopBatch * kThreads) {
      qwk::Bf16x8 v[kTopBatch];
      QW_UNROLL
      for (uint32_t c = 0; c < kTopBatch; ++c) {
        const uint32_t q = from + c * kThreads;
        if (q < nv) v[c] = qwk::load8(logits + 8 * q);
      }
      for (uint32_t c = 0; c < kTopBatch; ++c) {
        const uint32_t q = from + c * kThreads;
        if (q >= nv) break;
        const uint32_t in = n - 8 * q;
        QW_UNROLL
        for (uint32_t e = 0; e < 8; ++e) {
          const float l = ds::bf16_value(qwk::elem8(v[c], e));
          const bool above = l > best && e < in;
          best = above ? l : best;
          id = above ? 8 * q + e : id;
        }
      }
    }
    sh.first[t] = t < nv ? candidate(best, id) : 0;
  });
  const uint32_t shares = nv < MU_TOP ? nv : MU_TOP;
  par.run([&](uint32_t t) {
    const uint64_t v = sh.first[t];
    uint32_t above = 0;
    QW_UNROLL
    for (uint32_t j = 0; j < kThreads; ++j) above += sh.first[j] > v ? 1u : 0u;
    if (v == 0 || above >= MU_TOP) return;
    sh.share[above] = t;
    if (above == MU_TOP - 1) sh.least = v;
  });
  const uint32_t each = (nv + kThreads - 1) / kThreads;
  par.run([&](uint32_t t) {
    for (uint32_t i = 0; i < MU_TOP; ++i) sh.best[t][i] = 0;
    for (uint32_t from = t; from < shares * each; from += kTopBatch * kThreads) {
      qwk::Bf16x8 v[kTopBatch];
      uint32_t of[kTopBatch];
      QW_UNROLL
      for (uint32_t c = 0; c < kTopBatch; ++c) {
        const uint32_t j = from + c * kThreads;
        of[c] = j < shares * each ? sh.share[j / each] + j % each * kThreads : nv;
        if (of[c] < nv) v[c] = qwk::load8(logits + 8 * of[c]);
      }
      for (uint32_t c = 0; c < kTopBatch; ++c) {
        if (of[c] >= nv) continue;
        for (uint32_t e = 0; e < 8; ++e) {
          const uint32_t id = 8 * of[c] + e;
          const uint64_t k = candidate(ds::bf16_value(qwk::elem8(v[c], e)), id);
          if (id < n && k >= sh.least) insert(sh.best[t], k);
        }
      }
    }
  });
  for (uint32_t step = 1; step < kThreads; step *= 2) {
    par.run([&](uint32_t t) {
      if (t % (2 * step) != 0) return;
      for (uint32_t i = 0; i < MU_TOP && sh.best[t + step][i] != 0; ++i) {
        insert(sh.best[t], sh.best[t + step][i]);
      }
    });
  }
  par.run([&](uint32_t t) {
    if (t >= MU_TOP) return;
    const uint32_t id = 0xffffffffu - static_cast<uint32_t>(sh.best[0][t]);
    p.ids[static_cast<uint64_t>(row) * MU_TOP + t] = id;
    p.values[static_cast<uint64_t>(row) * MU_TOP + t] = logits[id];
  });
}

// ---- the selector ----

// One pair a thread, a row a block.
DS_FN void scores_thread(const MuScoresParams& p, uint32_t row, uint32_t t) {
  if (row >= p.rows) return;
  const uint64_t r = row;
  const uint32_t before = t / MU_TOP, i = t % MU_TOP;
  const uint32_t from = row % p.block == 0 ? p.anchors[row / p.block]
                                           : p.ids[(r - 1) * MU_TOP + before];
  const uint32_t to = p.ids[r * MU_TOP + i];
  const uint16_t* u = p.predecessor + static_cast<uint64_t>(from) * p.rank;
  const uint16_t* s = p.successor + static_cast<uint64_t>(to) * p.rank;
  const uint16_t* z = p.z + r * p.rank;
  auto term = [&](uint32_t j) {
    return ds::bf16_round(ds::bf16_value(u[j]) * ds::bf16_value(z[j])) * ds::bf16_value(s[j]);
  };
  float acc[16];
  for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
  const uint32_t full = p.rank & ~15u;
  for (uint32_t j = 0; j < full; j += 16) {
    QW_UNROLL
    for (uint32_t l = 0; l < 16; ++l) acc[l] = acc[l] + term(j + l);
  }
  float tail = 0.0f;
  for (uint32_t j = full; j < p.rank; ++j) tail = tail + term(j);
  p.scores[(r * MU_TOP + before) * MU_TOP + i] =
      ds::bf16_value(p.values[r * MU_TOP + i]) + ds::pinned_reduce(acc, tail);
}

DS_FN uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
// `sampling::uniform` on the target's own stream.
DS_FN double uniform(uint64_t seed, uint64_t position) {
  const uint64_t w = mix64(mix64(seed) ^ mix64(position * 0x9e3779b97f4a7c15ull));
  return static_cast<double>(w >> 40) * (1.0 / 16777216.0);
}

// `f64::total_cmp`, as an unsigned key.
DS_FN uint64_t total_key(double x) {
  uint64_t b = ds::f64_bits(x);
  b ^= static_cast<uint64_t>(static_cast<int64_t>(b) >> 63) >> 1;
  return b ^ ds::kSign64;
}

// `sampling::sample` over `MU_TOP` scores as if they were a whole vocabulary. Its
// exponential goes on through the subnormals where `ds::det_exp` gives 0, below
// e^-708; beside the best score's 1 such a mass moves no sum, and no uniform under 1
// draws it.
DS_FN uint32_t sample(const float* s, const MuPathSeq& q, uint64_t position) {
  constexpr uint32_t n = MU_TOP;
  const double t = static_cast<double>(q.temperature);
  double p[n];
  double top = ds::f64_from_bits(0xfff0000000000000ull);
  for (uint32_t i = 0; i < n; ++i) {
    const double v = static_cast<double>(s[i]) / t;
    if (v > top) top = v;
  }
  double sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    p[i] = ds::det_exp(static_cast<double>(s[i]) / t - top);
    sum = sum + p[i];
  }
  for (uint32_t i = 0; i < n; ++i) p[i] = p[i] / sum;
  if (q.top_k > 0 || q.top_p < 1.0f || q.min_p > 0.0f) {
    // `rank[i]`: the place of `i` by probability, ties to the lower id.
    uint32_t rank[n], order[n];
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t before = 0;
      for (uint32_t j = 0; j < n; ++j) {
        const uint64_t a = total_key(p[j]), b = total_key(p[i]);
        before += a > b || (a == b && j < i) ? 1u : 0u;
      }
      rank[i] = before;
      order[before] = i;
    }
    // The mass of the first `m` ranks, summed in id order.
    auto mass = [&](uint32_t m) {
      double c = 0.0;
      for (uint32_t i = 0; i < n; ++i) {
        if (rank[i] < m) c = c + p[i];
      }
      return c;
    };
    uint32_t keep = q.top_k > 0 && q.top_k < n ? q.top_k : n;
    if (q.top_p < 1.0f) {
      const double target = static_cast<double>(q.top_p) * mass(keep);
      uint32_t lo = 1, hi = keep;
      while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (mass(mid) >= target) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      keep = lo;
    }
    if (q.min_p > 0.0f) {
      const double least = static_cast<double>(q.min_p) * p[order[0]];
      uint32_t cut = 0;
      while (cut < keep && p[order[cut]] >= least) ++cut;
      keep = cut > 0 ? cut : 1;
    }
    const double kept = mass(keep);
    for (uint32_t i = 0; i < n; ++i) p[i] = rank[i] < keep ? p[i] / kept : 0.0;
  }
  double total = 0.0;
  for (uint32_t i = 0; i < n; ++i) total = total + p[i];
  const double target = uniform(q.seed, position) * total;
  uint32_t last = 0;
  double c = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    c = c + p[i];
    if (p[i] > 0.0) {
      if (c > target) return i;
      last = i;
    }
  }
  return last;
}

// One sequence a thread.
DS_FN void path_thread(const MuPathParams& p, uint32_t s) {
  if (s >= p.sequences) return;
  const MuPathSeq q = p.seqs[s];
  uint32_t at = 0;
  for (uint32_t step = 0; step < p.block; ++step) {
    const uint64_t row = static_cast<uint64_t>(s) * p.block + step;
    const uint32_t* ids = p.ids + row * MU_TOP;
    const float* scores = p.scores + (row * MU_TOP + at) * MU_TOP;
    if (q.temperature == 0.0f) {
      at = 0;
      for (uint32_t i = 1; i < MU_TOP; ++i) {
        if (ds::topk_before(scores[i], i, scores[at], at)) at = i;
      }
    } else {
      uint32_t place[MU_TOP];
      float by_id[MU_TOP];
      for (uint32_t i = 0; i < MU_TOP; ++i) {
        uint32_t lower = 0;
        for (uint32_t j = 0; j < MU_TOP; ++j) lower += ids[j] < ids[i] ? 1u : 0u;
        place[lower] = i;
        by_id[lower] = scores[i];
      }
      at = place[sample(by_id, q, q.first + step)];
    }
    p.drafts[row] = ids[at];
  }
}

// ---- the reference products ----

// One output a thread.
DS_FN void lin4_thread(const MuLin4Params& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t n = bx * kThreads + t;
  if (row >= p.rows || n >= p.n) return;
  const uint8_t* x = p.x + static_cast<uint64_t>(row) * (p.k / 2);
  const uint8_t* w = p.w + static_cast<uint64_t>(n) * (p.k / 2);
  const uint32_t blocks = p.k / MU_BLOCK, full = blocks & ~15u;
  float acc[16];
  for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
  float tail = 0.0f;
  for (uint32_t b = 0; b < blocks; ++b) {
    int32_t dot = 0;
    for (uint32_t j = b * MU_BLOCK; j < (b + 1) * MU_BLOCK; ++j) {
      dot += ds::e2m1_times_2(ds::fp4_nibble(x, j)) * ds::e2m1_times_2(ds::fp4_nibble(w, j));
    }
    const float scale = ds::e4m3_decode(p.x_scales[scale_at(row, b, p.k)]) *
                        ds::e4m3_decode(p.w_scales[scale_at(n, b, p.k)]);
    const float term = static_cast<float>(dot) * 0.25f * scale;
    if (b < full) {
      acc[b % 16] = acc[b % 16] + term;
    } else {
      tail = tail + term;
    }
  }
  p.out[static_cast<uint64_t>(row) * p.n + n] =
      ds::bf16_store(ds::bf16_round(ds::pinned_reduce(acc, tail) * p.alpha));
}

DS_FN void lin16_thread(const MuLin16Params& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t n = bx * kThreads + t;
  if (row >= p.rows || n >= p.n) return;
  const float v = qwk::pinned_dot_bf16(p.x + static_cast<uint64_t>(row) * p.k,
                                       p.w + static_cast<uint64_t>(n) * p.k, p.k);
  p.out[static_cast<uint64_t>(row) * p.n + n] = ds::bf16_store(ds::bf16_round(v * p.alpha));
}

}  // namespace muk
