// The Muse Glimmer 1.5 kernels that run once or twice a layer over every row, in the form
// for many rows: the SwiGLU's quantiser and the joined norms. Each has the bits of its
// reference form in `muse_ops.cuh` (`quant_thread`, `norms_block`) for every input. They are
// written with fused multiply-adds (`fma32`, and no other operation is fused), which IEEE
// rounds alike on a host and a device, so the host check speaks for both.
//
// What a launch costs at many rows, and what each form does about it:
//
// - The quantiser is arithmetic, over half of it the SiLU's. `silu_fused` takes its
//   exponential and its reciprocal in fused steps and divides nothing, `e2m1_finite` takes
//   one path for every code, and a block tests once for a NaN.
// - The norms mostly wait, for a sum whose order is fixed and for memory, so what counts is
//   how many rows a processor holds at once. Two share a block of 128 threads, and a warp
//   for their sums; only the row that is summed is in shared memory, and the weights are
//   read where they are used.
#pragma once

#include "muse_ops.cuh"

namespace muk {

DS_FN float fma32(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}
// As an operand of another instruction, where the bits' own form would be one of its own.
DS_FN float magnitude(float x) {
#if defined(__CUDA_ARCH__)
  return fabsf(x);
#else
  return std::fabs(x);
#endif
}
DS_FN bool unordered(float a, float b) { return !(a <= b) & !(a > b); }
// The lesser of two values, and the other where one is a NaN.
DS_FN float min32(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fminf(a, b);
#else
  return std::fmin(a, b);
#endif
}
DS_FN float max32(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fmaxf(a, b);
#else
  return std::fmax(a, b);
#endif
}

// ---- the quantiser ----

// `silu` to BF16: the two round to the same value for every BF16 `x`, and that is all that
// is claimed. The constants were searched for it, from the exponential's Taylor series and
// a cubic through `1 / d`.
DS_FN float silu_fused(float x) {
  const float c = min32(magnitude(x), 128.0f);  // 128 for a NaN, which the product passes on
  // `h = e^(-c/2) = 2^n · 2^r`, `n` in the low bits of `t`; `p` is near 1, so adding `n` to
  // its exponent is exact.
  const float t = fma32(c, -0.721347213f, kToInteger);
  const float r = fma32(c, -0.721347213f, -(t - kToInteger));
  float p = fma32(0.00960990414f, r, 0.0557802543f);
  p = fma32(p, r, 0.240238786f);
  p = fma32(p, r, 0.693133175f);
  p = fma32(p, r, 1.0f);
  const float h = ds::f32_from_bits(ds::f32_bits(p) + (ds::f32_bits(t) << 23));
  // `1 / (1 + h²)`, the divisor within [1, 2], by one of Newton's steps.
  const float d = fma32(h, h, 1.0f);
  float i = fma32(fma32(-0.221387222f, d, 1.32898474f), d, -2.93337393f);
  i = fma32(i, d, 2.82176065f);
  i = fma32(i, fma32(-d, i, 1.0f), i);
  const bool below = x < 0.0f;
  return (below ? -c * h : x) * i * (below ? h : 1.0f);
}

// `e2m1_code` of a value that is not a NaN. A code's step is half of the power of two at or
// under the value, and a half from 2 down; adding 2^23 such steps rounds to it, ties to even,
// and leaves the count of steps in the sum's low bits.
DS_FN uint32_t e2m1_finite(float v) {
  const float u = min32(magnitude(v), 6.0f);
  const uint32_t e = ds::f32_bits(u) & 0x7f800000u;
  const uint32_t power = e > 0x3f800000u ? e : 0x3f800000u;
  const uint32_t big = power + (22u << 23);
  const uint32_t steps = ds::f32_bits(u + ds::f32_from_bits(big)) - big;
  // Two codes more a doubling.
  return (steps + (power >> 22) - 254u) | ((ds::f32_bits(v) >> 28) & 8u);
}

// `quantise`, with the blocks that hold a NaN left to it.
DS_FN uint32_t quantise_fused(const float* v, float gain, float back, uint32_t* w) {
  float amax = 0.0f;
  QW_UNROLL
  for (uint32_t j = 0; j < MU_BLOCK; ++j) amax = max32(amax, magnitude(v[j]));
  const Scale s = e4m3_scale(gain * (amax * ds::f32_from_bits(ds::kInv6Bits)));
  const float m = s.value != 0.0f ? 1.0f / (s.value * back) : 0.0f;
  float q[MU_BLOCK];
  QW_UNROLL
  for (uint32_t j = 0; j < MU_BLOCK; ++j) q[j] = v[j] * m;
  // `|` and not `||`: one branch for the block.
  bool nan = false;
  QW_UNROLL
  for (uint32_t j = 0; j < MU_BLOCK; j += 2) nan = nan | unordered(q[j], q[j + 1]);
  if (nan) return quantise(v, gain, back, w);
  uint32_t lo = 0, hi = 0;
  QW_UNROLL
  for (uint32_t j = 0; j < 8; ++j) {
    lo |= e2m1_finite(q[j]) << (4 * j);
    hi |= e2m1_finite(q[j + 8]) << (4 * j);
  }
  w[0] = lo, w[1] = hi;
  return s.code;
}

// One block of a row, as `quant_thread`.
DS_FN void quant_thread_fused(const MuQuantParams& p, uint32_t item) {
  const uint32_t blocks = p.k / MU_BLOCK;
  const uint32_t row = item / blocks, b = item % blocks;
  if (row >= p.rows) return;
  const uint64_t at = static_cast<uint64_t>(row) * p.x_stride + b * MU_BLOCK;
  const qwk::Bf16x8 x[2] = {qwk::load8(p.x + at), qwk::load8(p.x + at + 8)};
  float v[MU_BLOCK];
  if (p.gate != nullptr) {
    const qwk::Bf16x8 g[2] = {qwk::load8(p.gate + at), qwk::load8(p.gate + at + 8)};
    QW_UNROLL
    for (uint32_t j = 0; j < MU_BLOCK; j += 2) {
      const uint32_t gs = g[j / 8].w[j % 8 / 2], xs = x[j / 8].w[j % 8 / 2];
      const uint32_t s = bf16x2(silu_fused(low(gs)), silu_fused(high(gs)));
      const uint32_t y = bf16x2(low(s) * low(xs), high(s) * high(xs));
      v[j] = low(y), v[j + 1] = high(y);
    }
  } else {
    QW_UNROLL
    for (uint32_t j = 0; j < MU_BLOCK; j += 2) {
      const uint32_t xs = x[j / 8].w[j % 8 / 2];
      v[j] = low(xs), v[j + 1] = high(xs);
    }
  }
  uint32_t w[2];
  const uint32_t code = quantise_fused(v, p.gain, p.back, w);
  store_codes(p.codes + static_cast<uint64_t>(row) * (p.k / 2) + b * (MU_BLOCK / 2), w);
  p.scales[scale_at(row, b, p.k)] = static_cast<uint8_t>(code);
}

// ---- a layer's output normed, added to the stream, and the stream normed ----

constexpr uint32_t kNormsThreads = 128;
constexpr uint32_t kNormsRows = 2;
// A row's place: its width and 32 bytes, so that the two rows' sums, one in each half of a
// warp, read different banks.
constexpr uint32_t kNormsPlace = kNormsWidth + 16;

struct QW_ALIGN16 NormsRows {
  uint16_t h[kNormsRows][kNormsPlace];  // the layer's output, then the stream
  float lanes[kNormsRows][16];
  float r[kNormsRows];
};

// Block `bx` of a launch whose blocks take `per` rows each, one or two: `norms_block` of
// each of its rows.
template <class P>
DS_FN void norms_rows(const MuNormsParams& p, uint32_t bx, uint32_t per, const P& par,
                      NormsRows& sh) {
  const uint32_t first = bx * per;
  if (first >= p.rows) return;
  const uint32_t count = p.rows - first < per ? p.rows - first : per;
  const uint32_t n = p.n, nv = n / 8;
  const uint64_t base = static_cast<uint64_t>(first) * n;
  par.run([&](uint32_t t) {
    for (uint32_t i = 0; i < count; ++i) {
      for (uint32_t q0 = t; q0 < nv; q0 += 4 * kNormsThreads) {
        qwk::Bf16x8 x[4];
        QW_UNROLL
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t q = q0 + c * kNormsThreads;
          if (q < nv) x[c] = qwk::load8(p.x + base + i * n + 8 * q);
        }
        QW_UNROLL
        for (uint32_t c = 0; c < 4; ++c) {
          const uint32_t q = q0 + c * kNormsThreads;
          if (q < nv) qwk::store8(sh.h[i] + 8 * q, x[c]);
        }
      }
    }
  });
  // `sh.r` of the staged rows: each sum on 16 lanes, one after another in the reference's
  // order, a row in each half of the first warp.
  auto factors = [&](float eps) {
    par.run([&](uint32_t t) {
      const uint32_t i = t / 16;
      if (i >= count) return;
      const uint16_t* of = sh.h[i];
      float acc = 0.0f;
#if defined(__CUDA_ARCH__)
#pragma unroll 16
#endif
      for (uint32_t e = t % 16; e < n; e += 16) {
        const float v = ds::bf16_value(of[e]);
        acc = acc + v * v;
      }
      sh.lanes[i][t % 16] = acc;
    });
    par.run([&](uint32_t t) {
      if (t >= count) return;
      float acc[16];
      for (int j = 0; j < 16; ++j) acc[j] = sh.lanes[t][j];
      sh.r[t] = ds::rms_factor(ds::pinned_reduce(acc, 0.0f), n, eps);
    });
  };
  factors(p.x_eps);
  par.run([&](uint32_t t) {
    for (uint32_t i = 0; i < count; ++i) {
      const float r = sh.r[i];
      uint16_t* stream = p.h + base + i * n;
      for (uint32_t q0 = t; q0 < nv; q0 += 2 * kNormsThreads) {
        qwk::Bf16x8 h[2];
        qwk::F32x8 w[2];
        QW_UNROLL
        for (uint32_t c = 0; c < 2; ++c) {
          const uint32_t q = q0 + c * kNormsThreads;
          if (q < nv) h[c] = qwk::load8(stream + 8 * q), w[c] = qwk::load8f(p.x_weight + 8 * q);
        }
        QW_UNROLL
        for (uint32_t c = 0; c < 2; ++c) {
          const uint32_t q = q0 + c * kNormsThreads;
          if (q >= nv) continue;
          const qwk::Bf16x8 x = qwk::load8(sh.h[i] + 8 * q);
          QW_UNROLL
          for (uint32_t e = 0; e < 4; ++e) {
            const uint32_t y =
                bf16x2(w[c].f[2 * e] * (low(x.w[e]) * r), w[c].f[2 * e + 1] * (high(x.w[e]) * r));
            h[c].w[e] = bf16x2(low(h[c].w[e]) + low(y), high(h[c].w[e]) + high(y));
          }
          qwk::store8(sh.h[i] + 8 * q, h[c]);
          qwk::store8(stream + 8 * q, h[c]);
        }
      }
    }
  });
  factors(p.h_eps);
  // Elements `8q .. 8q + 8` of row `i`'s norm, under their weights.
  auto normed = [&](uint32_t i, uint32_t q, const qwk::F32x8& w, float r) {
    const qwk::Bf16x8 h = qwk::load8(sh.h[i] + 8 * q);
    qwk::Bf16x8 o;
    QW_UNROLL
    for (uint32_t e = 0; e < 4; ++e) {
      o.w[e] = bf16x2(w.f[2 * e] * (low(h.w[e]) * r), w.f[2 * e + 1] * (high(h.w[e]) * r));
    }
    return o;
  };
  par.run([&](uint32_t t) {
    for (uint32_t i = 0; i < count; ++i) {
      const float r = sh.r[i];
      if (p.codes == nullptr) {
        uint16_t* out = p.out + base + i * n;
        for (uint32_t q0 = t; q0 < nv; q0 += 2 * kNormsThreads) {
          qwk::F32x8 w[2];
          QW_UNROLL
          for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t q = q0 + c * kNormsThreads;
            if (q < nv) w[c] = qwk::load8f(p.h_weight + 8 * q);
          }
          QW_UNROLL
          for (uint32_t c = 0; c < 2; ++c) {
            const uint32_t q = q0 + c * kNormsThreads;
            if (q < nv) qwk::store8(out + 8 * q, normed(i, q, w[c], r));
          }
        }
        continue;
      }
      for (uint32_t b = t; b < n / MU_BLOCK; b += kNormsThreads) {
        const qwk::F32x8 w[2] = {qwk::load8f(p.h_weight + MU_BLOCK * b),
                                 qwk::load8f(p.h_weight + MU_BLOCK * b + 8)};
        const qwk::Bf16x8 o[2] = {normed(i, 2 * b, w[0], r), normed(i, 2 * b + 1, w[1], r)};
        float v[MU_BLOCK];
        QW_UNROLL
        for (uint32_t j = 0; j < MU_BLOCK; j += 2) {
          v[j] = low(o[j / 8].w[j % 8 / 2]), v[j + 1] = high(o[j / 8].w[j % 8 / 2]);
        }
        uint32_t code[2];
        const uint32_t scale = quantise_fused(v, p.gain, p.back, code);
        store_codes(p.codes + (base + i * n) / 2 + b * (MU_BLOCK / 2), code);
        p.scales[scale_at(first + i, b, n)] = static_cast<uint8_t>(scale);
      }
    }
  });
}

}  // namespace muk
