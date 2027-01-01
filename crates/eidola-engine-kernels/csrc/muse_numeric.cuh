// Muse Glimmer 1.5's scalar functions in f32 and without branches, each with the bits of
// its reference in `ds_numeric.cuh` (which takes the exponentials in f64):
//
// - `silu`, `sigmoid` and `tanh` are functions of one BF16 value whose result is rounded to
//   BF16: that is `bf16(f32(y))` of the reference's f64 `y` for every input but one (at
//   -inf the reference's `silu` is a NaN, and this one -0);
// - `e2m1_code` and `e4m3_scale` are functions of an f32.
//
// `eidola-engine-cuda`'s `tests/muse_kernels_host.rs` checks them all over their whole
// domains. They hold no fused multiply-add, so the host check speaks for the device. Of
// `bf16x2` it does not: a GPU has an instruction for it, which the device tests check.
#pragma once

#include "ds_numeric.cuh"

namespace muk {

// `ds::bf16_round` of two values, packed: `a` in the low half. A NaN is stored as 0x7fff,
// the instruction's own.
DS_FN uint32_t bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__)
  // As the toolkit's `__floats2bfloat162_rn` (`cuda_bf16.hpp`): nearest, ties to even,
  // subnormals kept.
  uint32_t r;
  asm("{ cvt.rn.bf16x2.f32 %0, %2, %1;}\n" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  auto one = [](float x) -> uint32_t {
    return ds::is_nan(x) ? 0x7fffu : ds::bf16_bits(ds::bf16_round(x));
  };
  return one(a) | one(b) << 16;
#endif
}
DS_FN float low(uint32_t v) { return ds::f32_from_bits(v << 16); }
DS_FN float high(uint32_t v) { return ds::f32_from_bits(v & 0xffff0000u); }

// 1.5·2^23: adding it rounds to an integer, left in the low bits of the sum.
constexpr float kToInteger = 12582912.0f;
// 2^n, `n` in [-126, 127].
DS_FN float pow2_f32(int32_t n) { return ds::f32_from_bits(static_cast<uint32_t>(n + 127) << 23); }

// `e^(-a/2)` for `a` in [0, 128], to about 2^-18: a polynomial chosen so that the two
// functions below are right, and no better than that takes.
DS_FN float exp_half(float a) {
  const float y = a * -0.5f;
  const float t = y * 1.44269504f + kToInteger;
  const float r = y - (t - kToInteger) * 0.693147182f;
  float p = 0.0408f;
  p = p * r + 0.1676f;
  p = p * r + 0.50015f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  // Times 2^n, `n` the low bits of `t`, exactly. A product and not a sum in the exponent's
  // field, where the bits of a NaN could add up to a number.
  return p * ds::f32_from_bits(0x3f800000u + (ds::f32_bits(t) << 23));
}
// `1 / (1 + e^-x)`, and `x` times it. Below zero they are taken as `h / (1 + h²)·h` with
// `h = e^(x/2)`, which no step but the last can carry under the normal numbers.
DS_FN float sigmoid(float x) {
  const float a = ds::abs32(x);
  const float h = exp_half(a > 128.0f ? 128.0f : a);  // a NaN stays one
  const bool below = x < 0.0f;
  return (below ? h : 1.0f) / (1.0f + h * h) * (below ? h : 1.0f);
}
DS_FN float silu(float x) {
  const float a = ds::abs32(x);
  // From -128 down the product is under every BF16 value, so the factor may stop there.
  const float c = a > 128.0f ? 128.0f : a;
  const float h = exp_half(c);
  const bool below = x < 0.0f;
  return (below ? -c * h : x) / (1.0f + h * h) * (below ? h : 1.0f);
}

// `(1 - e) / (1 + e)`, `e = e^(-2|x|)`, with `x`'s sign; `x` itself under 2^-12.
DS_FN float tanh(float x) {
  const float a = ds::abs32(x);
  const float a2 = a >= 64.0f ? 128.0f : 2.0f * a;
  // `e^-a2 = (1 + q)·2^n`, by Taylor's polynomial: `q` is near `-a2` where that is small.
  const float t = a2 * -1.44269504f + kToInteger;
  const float n = t - kToInteger;
  const float r = (-a2 - n * 0.693145752f) - n * 1.42860677e-6f;  // ln 2 in two parts
  float p = 1.98412701e-4f;  // 1 / 7!
  p = p * r + 1.38888892e-3f;
  p = p * r + 8.33333377e-3f;
  p = p * r + 4.16666679e-2f;
  p = p * r + 0.166666672f;
  p = p * r + 0.5f;
  const float q = r + (r * r) * p;
  const int32_t ni = static_cast<int32_t>(ds::f32_bits(t) - ds::f32_bits(kToInteger));
  const float s = pow2_f32(ni > -126 ? ni : -126);
  const float m = q * s + (s - 1.0f);  // e - 1
  return a < 2.44140625e-4f ? x : ds::copysign32(-m / (2.0f + m), x);
}

// `ds::e2m1_encode`: from 1 up the two leading bits rounded to nearest even; below, a sum
// whose last place is half a step.
DS_FN uint32_t e2m1_code(float v) {
  const uint32_t b = ds::f32_bits(v), a = b & ~ds::kSign32;
  const uint32_t big = a < 0x40c00000u ? a : 0x40c00000u;
  const uint32_t high = ((big + 0x1fffffu + ((big >> 22) & 1u)) >> 22) - 252u;
  const uint32_t low = ds::f32_bits(ds::f32_from_bits(a) + 4194304.0f) - 0x4a800000u;
  const uint32_t code = (a < 0x3f800000u ? low : high) | ((b >> 28) & 8u);
  return a > 0x7f800000u ? 0u : code;
}

// `ds::e4m3_encode` of a value that is not negative, and the code's value.
struct Scale {
  uint32_t code;
  float value;
};
DS_FN Scale e4m3_scale(float v) {
  const uint32_t a = ds::f32_bits(v);
  const uint32_t big = a < 0x43e00000u ? a : 0x43e00000u;
  const uint32_t high = (big + 0x7ffffu + ((big >> 20) & 1u)) >> 20;
  const uint32_t low = ds::f32_bits(v + 16384.0f) - 0x46800000u;
  // Below 2^-6 a code is the value in steps of 2^-9.
  const bool under = a < 0x3c800000u;
  if (a > 0x7f800000u) return {0u, 0.0f};
  return {under ? low : high - 960u, under ? (v + 16384.0f) - 16384.0f : ds::f32_from_bits(high << 20)};
}

}  // namespace muk
