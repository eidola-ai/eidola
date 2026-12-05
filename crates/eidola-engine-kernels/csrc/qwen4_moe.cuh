// The Qwen4 mixture of experts' kernel bodies: the router, the gathered
// quantiser, the SwiGLU with the down projection's quantiser, the exact
// profile's expert GEMM, and the output's sum fused into the residual combine.
// One source for the device and the host check, each bit-identical to the
// function of `eidola-engine-model`'s `src/qwen4/moe.rs` (and `linear.rs`)
// named beside it, in `qwen4_ops.cuh`'s shapes and with its helpers.
#pragma once

#include "qwen4_moe_abi.cuh"
#include "qwen4_ops.cuh"

namespace q4k {

// `f32::total_cmp`'s order as a signed integer: a negative value's magnitude
// bits flipped, so every f32 (each NaN and both zeros included) has its place.
DS_FN int32_t total_key(float x) {
  const uint32_t b = ds::f32_bits(x);
  return static_cast<int32_t>(b ^ ((b & 0x80000000u) != 0 ? 0x7fffffffu : 0u));
}

// ---- the router (`moe::route`) ----

// A block a row, thread `t` its experts `t` and `t + kRouteThreads`.
constexpr uint32_t kRouteThreads = 128;
static_assert(2 * kRouteThreads >= QW4_EXPERTS_MAX, "two experts a thread");

struct RouteShared {
  float prob[QW4_EXPERTS_MAX];
  // Each expert's place in the selection order (`sort_key`).
  uint64_t sort[QW4_EXPERTS_MAX];
  float m[kRouteThreads];
  float acc[16];
  float tail;
  float top[QW4_TOP_K_MAX];
};

// The router's selection order as one unsigned integer: the probability's
// total order (`total_key`, its sign bit flipped so that unsigned order is
// signed order) above the expert's index reversed, so that of two equal
// probabilities the lower expert is the greater. Expert `e`'s rank is then the
// number of experts whose key exceeds its own.
DS_FN uint64_t sort_key(float prob, uint32_t e) {
  const uint32_t hi = static_cast<uint32_t>(total_key(prob)) ^ 0x80000000u;
  return (static_cast<uint64_t>(hi) << 32) | (0xffffffffu - e);
}

// Row `row`, one block, six phases. Each step is the serial router's, spread
// over the block:
//
// - the logits, and each thread's maximum of its experts';
// - every thread the block's maximum from the threads' (in an order of its
//   own: the maximum of a set is one value but for the sign of a zero, and
//   `l − ±0` differs only at `l = −0`, where both exponentials are 1), then
//   its experts' exponentials;
// - the normaliser in the pinned order itself: lane `j < 16` summing the terms
//   `≡ j (mod 16)`, one thread the tail;
// - every thread the halving tree over the lanes (the same additions in the
//   same order), the tail, and its experts' probabilities and sort keys;
// - each expert's rank, the experts before it in the order the serial picks
//   them in (`sort_key`), counted over every expert with no early exit, both
//   of a thread's experts against each key read; the top `k` written;
// - thread `j < k` weight `j`.
template <class P>
DS_DEV void route_block(const Qw4RouteParams& p, uint32_t row, const P& par, RouteShared& sh) {
  if (row >= p.rows) return;
  const uint16_t* l = p.logits + static_cast<uint64_t>(row) * p.logits_stride;
  const uint32_t n = p.num_experts;
  constexpr uint32_t T = kRouteThreads;
  par.run([&](uint32_t t) {
    float m = ds::f32_from_bits(0xff800000u);
    for (uint32_t e = t; e < n; e += T) {
      sh.prob[e] = value(l[e]);
      m = ds::max32(m, sh.prob[e]);
    }
    sh.m[t] = m;
  });
  par.run([&](uint32_t t) {
    float m4[4];
    for (uint32_t c = 0; c < 4; ++c) m4[c] = ds::f32_from_bits(0xff800000u);
    for (uint32_t u = 0; u < T; u += 4) {
      for (uint32_t c = 0; c < 4; ++c) m4[c] = ds::max32(m4[c], sh.m[u + c]);
    }
    const float m = ds::max32(ds::max32(m4[0], m4[1]), ds::max32(m4[2], m4[3]));
    for (uint32_t e = t; e < n; e += T) sh.prob[e] = ds::exp32(sh.prob[e] - m);
  });
  const uint32_t full = n & ~15u;
  par.run([&](uint32_t t) {
    if (t < 16) {
      float acc = 0.0f;
      for (uint32_t e = t; e < full; e += 16) acc = acc + sh.prob[e];
      sh.acc[t] = acc;
    } else if (t == 16) {
      float tail = 0.0f;
      for (uint32_t e = full; e < n; ++e) tail = tail + sh.prob[e];
      sh.tail = tail;
    }
  });
  par.run([&](uint32_t t) {
    float acc[16];
    for (uint32_t j = 0; j < 16; ++j) acc[j] = sh.acc[j];
    for (uint32_t w = 8; w > 0; w >>= 1) {
      for (uint32_t j = 0; j < w; ++j) acc[j] = acc[j] + acc[j + w];
    }
    const float s = acc[0] + sh.tail;
    for (uint32_t e = t; e < n; e += T) {
      sh.prob[e] = sh.prob[e] / s;
      sh.sort[e] = sort_key(sh.prob[e], e);
    }
  });
  int32_t* experts = p.experts + static_cast<uint64_t>(row) * p.top_k;
  par.run([&](uint32_t t) {
    // Experts `t` and `t + T`; an expert past `n` ranks nowhere (its key is the
    // greatest, which no key exceeds, and it is not written).
    const uint64_t none = ~static_cast<uint64_t>(0);
    const uint64_t k0 = t < n ? sh.sort[t] : none;
    const uint64_t k1 = t + T < n ? sh.sort[t + T] : none;
    uint32_t r0 = 0;
    uint32_t r1 = 0;
    for (uint32_t f = 0; f < n; ++f) {
      const uint64_t other = sh.sort[f];
      r0 += other > k0 ? 1u : 0u;
      r1 += other > k1 ? 1u : 0u;
    }
    if (t < n && r0 < p.top_k) {
      sh.top[r0] = sh.prob[t];
      experts[r0] = static_cast<int32_t>(t);
    }
    if (t + T < n && r1 < p.top_k) {
      sh.top[r1] = sh.prob[t + T];
      experts[r1] = static_cast<int32_t>(t + T);
    }
  });
  par.run([&](uint32_t t) {
    if (t >= p.top_k) return;
    float* weights = p.weights + static_cast<uint64_t>(row) * p.top_k;
    const float d = p.norm_topk != 0 ? ds::pinned_sum(sh.top, p.top_k) : 1.0f;
    weights[t] = ds::bf16_round(p.norm_topk != 0 ? sh.top[t] / d : sh.top[t]);
  });
}

// ---- the quantisers (`linear::act_quant`, as `eidola_qwen_quant`) ----

// A warp a 128-block of one row, lane `l` its elements `4l .. 4l + 4`: the
// lanes' maxima staged, the block's the integer maximum of them (in any order,
// as the butterfly's), then each lane's codes from the block's scale.
struct QuantShared {
  qwk::QuantLane v[kWarp];
  uint32_t m[kWarp];
};

DS_FN qwk::QuantLane lane_load(const uint16_t* x) {
  qwk::QuantLane v;
#if defined(__CUDACC__)
  const uint2 u = *reinterpret_cast<const uint2*>(x);
  v.w[0] = u.x;
  v.w[1] = u.y;
#else
  std::memcpy(v.w, x, sizeof v.w);
#endif
  return v;
}

DS_FN void store_word(uint8_t* codes, uint32_t word) {
#if defined(__CUDACC__)
  *reinterpret_cast<uint32_t*>(codes) = word;
#else
  std::memcpy(codes, &word, sizeof word);
#endif
}

DS_FN qwk::QuantScale block_scale(const QuantShared& sh) {
  uint32_t amax = 0;
  for (uint32_t j = 0; j < kWarp; ++j) amax = sh.m[j] > amax ? sh.m[j] : amax;
  return qwk::quant_block_scale(amax);
}

// Block `b` of token row `row`, into every one of its pairs' rows.
template <class P>
DS_DEV void quant_gather_item(const Qw4QuantGatherParams& p, uint32_t row, uint32_t b,
                              const P& par, QuantShared& sh) {
  par.run([&](uint32_t l) {
    sh.v[l] = lane_load(p.x + static_cast<uint64_t>(row) * p.x_stride + b * QW_BLOCK +
                        l * qwk::kQuantLane);
    sh.m[l] = qwk::quant_lane_amax(sh.v[l]);
  });
  par.run([&](uint32_t l) {
    const qwk::QuantScale sc = block_scale(sh);
    const uint32_t word = qwk::quant_lane_word(sh.v[l], sc);
    for (uint32_t j = 0; j < p.top_k; ++j) {
      const uint32_t dst =
          static_cast<uint32_t>(p.row_of[static_cast<uint64_t>(row) * p.top_k + j]);
      if (dst >= p.m_pad) {
        if (l == 0) ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
        continue;
      }
      store_word(p.codes + static_cast<uint64_t>(dst) * p.k + b * QW_BLOCK + l * qwk::kQuantLane,
                 word);
      if (l == 0) p.scales[static_cast<uint64_t>(b) * p.m_pad + dst] = sc.s;
    }
  });
}

// Block `b` of pair `i`'s row: `h = bf16(bf16(silu(g)) · u)` (`moe::swiglu`),
// quantised.
template <class P>
DS_DEV void swiglu_quant_item(const Qw4SwigluQuantParams& p, uint32_t i, uint32_t b,
                              const P& par, QuantShared& sh) {
  const uint32_t row = static_cast<uint32_t>(p.row_of[i]);
  if (row >= p.m_pad) {
    ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
    return;
  }
  const uint16_t* gu = p.gu + static_cast<uint64_t>(row) * p.gu_stride;
  par.run([&](uint32_t l) {
    qwk::QuantLane v;
    v.w[0] = 0;
    v.w[1] = 0;
    for (uint32_t j = 0; j < qwk::kQuantLane; ++j) {
      const uint32_t e = b * QW_BLOCK + l * qwk::kQuantLane + j;
      const float g = value(gu[e]);
      const float u = value(gu[p.inter + e]);
      const uint32_t h = store(ds::bf16_round(ds::bf16_round(ds::silu32(g)) * u));
      v.w[j / 2] |= h << (16 * (j % 2));
    }
    sh.v[l] = v;
    sh.m[l] = qwk::quant_lane_amax(v);
  });
  par.run([&](uint32_t l) {
    const qwk::QuantScale sc = block_scale(sh);
    store_word(p.codes + static_cast<uint64_t>(row) * p.inter + b * QW_BLOCK + l * qwk::kQuantLane,
               qwk::quant_lane_word(sh.v[l], sc));
    if (l == 0) p.scales[static_cast<uint64_t>(b) * p.m_pad + row] = sc.s;
  });
}

// ---- the expert GEMM (`linear::lin8_rows`, exact profile) ----

constexpr uint32_t kExpertPairs = qwk::kLinRows;

// Output `bx · 128 + t` of pairs `by · 8 ..`.
DS_FN void lin8_expert_thread(const Qw4Lin8ExpertParams& p, uint32_t bx, uint32_t by,
                              uint32_t t) {
  const uint32_t n = bx * kBlockThreads + t;
  if (n >= p.n) return;
  const uint32_t kb = p.k / QW_BLOCK;
  const uint32_t nb = p.n / QW_BLOCK;
  for (uint32_t r = 0; r < kExpertPairs; ++r) {
    const uint64_t i = static_cast<uint64_t>(by) * kExpertPairs + r;
    if (i >= p.pairs) return;
    const uint32_t row = static_cast<uint32_t>(p.row_of[i]);
    const uint32_t e = static_cast<uint32_t>(p.experts[i]);
    if (row >= p.m_pad || e >= p.num_experts) {
      ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
      continue;
    }
    const uint8_t* w = p.w + (static_cast<uint64_t>(e) * p.n + n) * p.k;
    const float* ws = p.w_scales + static_cast<uint64_t>(e) * kb * nb;
    const uint8_t* a = p.a + static_cast<uint64_t>(row) * p.k;
    float acc = 0.0f;
    for (uint32_t b = 0; b < kb; ++b) {
      const float dot = qwk::block_dot128(a + b * QW_BLOCK, w + b * QW_BLOCK);
      acc = ds::gemm_accumulate(acc, dot, p.a_scales[static_cast<uint64_t>(b) * p.m_pad + row],
                                ws[static_cast<uint64_t>(b) * nb + n / QW_BLOCK]);
    }
    p.out[static_cast<uint64_t>(row) * p.out_stride + n] = store(ds::bf16_round(acc));
  }
}

// ---- the output and the combine (`moe::moe` steps 3 and 4, `mixer::combine`) ----

// `ds::pinned_sum` of `k ≤ 16` terms held in registers: the 16 lanes only
// when the terms fill them, else the tail alone, after +0.
DS_FN float pinned_sum_16(const float (&x)[QW4_TOP_K_MAX], uint32_t k) {
  static_assert(QW4_TOP_K_MAX == 16, "one chunk of the pinned order");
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

// A block a row, its block output computed once and each stream combined
// from it; the new rows of as many streams as `row` holds are staged at once,
// their norms' lanes summed side by side.
constexpr uint32_t kFinalizeThreads = 512;
constexpr uint32_t kFinalizeRow = 16384;
static_assert(kFinalizeRow >= QW4_HIDDEN_MAX, "a stream's row");

struct FinalizeShared {
  int32_t src[QW4_TOP_K_MAX];
  float w[QW4_TOP_K_MAX];
  float sigma;
  uint16_t y[QW4_HIDDEN_MAX];
  uint16_t row[kFinalizeRow];
  float lanes[QW4_STREAMS_MAX][16];
  float tail[QW4_STREAMS_MAX];
  float r[QW4_STREAMS_MAX];
};

// Elements a thread of the finalize loads before it computes or stores any:
// each of its phases reads global memory once, so a row costs one round trip a
// phase rather than one an element (the compiler would otherwise order each
// load after the previous element's store).
constexpr uint32_t kFinalizeBatch = 16;
// Elements whose experts' outputs a thread gathers ahead (a word per rank each).
constexpr uint32_t kFinalizeTerms = 2;

// Row `row`: `mix_in_block` of every stream with the block output the
// experts', which is element `i`'s `bf16(Σ_j bf16(y_j · w_j))` (`pinned_sum`'s
// order from +0) and `bf16(routed + bf16(σ · z))`.
template <class P>
DS_DEV void moe_finalize_block(const Qw4MoeFinalizeParams& p, uint32_t row, const P& par,
                               FinalizeShared& sh) {
  const uint32_t n = p.hidden;
  const uint32_t k = p.top_k;
  constexpr uint32_t T = kFinalizeThreads;
  const uint64_t pair0 = static_cast<uint64_t>(row) * k;
  par.run([&](uint32_t t) {
    if (t < k) {
      sh.src[t] = p.row_of[pair0 + t];
      sh.w[t] = p.weights[pair0 + t];
      if (static_cast<uint32_t>(sh.src[t]) >= p.m_pad) ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
    } else if (t == QW4_TOP_K_MAX) {
      sh.sigma = ds::bf16_round(
          ds::sigmoid32(value(p.gate[static_cast<uint64_t>(row) * p.gate_stride])));
    }
  });
  par.run([&](uint32_t t) {
    const uint16_t* z = p.z + static_cast<uint64_t>(row) * p.z_stride;
    for (uint32_t i0 = t; i0 < n; i0 += T * kFinalizeTerms) {
      uint16_t yv[kFinalizeTerms][QW4_TOP_K_MAX];
      uint16_t zv[kFinalizeTerms];
      for (uint32_t b = 0; b < kFinalizeTerms; ++b) {
        const uint32_t i = i0 + b * T;
        if (i >= n) continue;
        zv[b] = z[i];
        for (uint32_t j = 0; j < QW4_TOP_K_MAX; ++j) {
          const uint32_t src = j < k ? static_cast<uint32_t>(sh.src[j]) : p.m_pad;
          yv[b][j] = src < p.m_pad ? p.y[static_cast<uint64_t>(src) * p.y_stride + i] : 0;
        }
      }
      for (uint32_t b = 0; b < kFinalizeTerms; ++b) {
        const uint32_t i = i0 + b * T;
        if (i >= n) continue;
        float terms[QW4_TOP_K_MAX];
        for (uint32_t j = 0; j < QW4_TOP_K_MAX; ++j) {
          terms[j] = j < k ? ds::bf16_round(value(yv[b][j]) * sh.w[j]) : 0.0f;
        }
        const float routed = ds::bf16_round(pinned_sum_16(terms, k));
        sh.y[i] = store(ds::bf16_round(routed + ds::bf16_round(sh.sigma * value(zv[b]))));
      }
    }
  });
  const uint32_t group = ds::min_u32(p.streams, kFinalizeRow / n);
  for (uint32_t s0 = 0; s0 < p.streams; s0 += group) {
    const uint32_t g = ds::min_u32(group, p.streams - s0);
    const uint64_t w0 = static_cast<uint64_t>(s0) * n;
    par.run([&](uint32_t t) {
      uint16_t* h = p.h + static_cast<uint64_t>(row) * p.h_stride + w0;
      const uint16_t* beta = p.beta + static_cast<uint64_t>(row) * p.beta_stride + s0;
      for (uint32_t x0 = t; x0 < g * n; x0 += T * kFinalizeBatch) {
        // Past the streams a lane reloads the last element, and stores nothing.
        uint16_t hv[kFinalizeBatch];
        uint16_t bv[kFinalizeBatch];
        for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
          const uint32_t x = ds::min_u32(x0 + b * T, g * n - 1);
          hv[b] = h[x];
          bv[b] = beta[x / n];
        }
        for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
          const uint32_t x = x0 + b * T;
          if (x >= g * n) continue;
          const float y = value(sh.y[x % n]);
          const uint16_t v = store(ds::bf16_round(value(hv[b]) + ds::bf16_round(y * value(bv[b]))));
          h[x] = v;
          sh.row[x] = v;
        }
      }
    });
    if (p.hn == nullptr) continue;
    par.run([&](uint32_t t) {
      if (t < 16 * g) {
        sh.lanes[t / 16][t % 16] = unit_lane(sh.row + (t / 16) * n, n, t % 16, true);
      } else if (t < 17 * g) {
        sh.tail[t - 16 * g] = unit_tail(sh.row + (t - 16 * g) * n, n, true);
      }
    });
    par.run([&](uint32_t t) {
      if (t < g) sh.r[t] = ds::rms_factor(unit_reduce(sh.lanes[t], sh.tail[t]), n, p.eps);
    });
    par.run([&](uint32_t t) {
      uint16_t* hn = p.hn + static_cast<uint64_t>(row) * p.hn_stride + w0;
      for (uint32_t x0 = t; x0 < g * n; x0 += T * kFinalizeBatch) {
        float nv[kFinalizeBatch];
        for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
          nv[b] = p.norm[w0 + ds::min_u32(x0 + b * T, g * n - 1)];
        }
        for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
          const uint32_t x = x0 + b * T;
          if (x < g * n) hn[x] = store(ds::rms_element(value(sh.row[x]), sh.r[x / n], nv[b]));
        }
      }
    });
  }
}

// ---- the grouped expert GEMM's per-group arrays ----

// Expert `e`'s entries in GEMM `gi`'s arrays, a thread's alone.
DS_FN void moe_groups_thread(const Qw4MoeGroupsParams& p, uint32_t gi, uint32_t e) {
  if (e >= p.experts) return;
  const Qw4GroupGemm& g = p.gemm[gi];
  const uint64_t groups = p.experts;
  // Each array's offset: the arrays in order, each from a multiple of 16 bytes.
  constexpr uint32_t kArrays = 11;
  constexpr uint32_t kElement[kArrays] = {12, 8, 8, 8, 8, 8, 20, 8, 20, 8, 8};
  uint64_t off[kArrays];
  uint64_t o = 0;
  for (uint32_t i = 0; i < kArrays; ++i) {
    off[i] = o;
    o = (o + kElement[i] * groups + 15) / 16 * 16;
  }
  // The gaps between the arrays, zero.
  if (e == 0) {
    for (uint32_t i = 0; i + 1 < kArrays; ++i) {
      for (uint64_t at = off[i] + kElement[i] * groups; at < off[i + 1]; ++at) g.arrays[at] = 0;
    }
  }
  int64_t start = 0;
  if (e > 0) {
    const int32_t prev = p.ends[e - 1];
    start = prev < 0 ? -1 : (static_cast<int64_t>(prev) + 127) / 128 * 128;
  }
  const int64_t end = p.ends[e];
  uint32_t rows = 0;
  if (start < 0 || end < start || end > static_cast<int64_t>(p.m_pad)) {
    ds::status_or(p.status, QW4_STATUS_BAD_GROUPS);
    start = 0;
  } else {
    rows = static_cast<uint32_t>(end - start);
  }
  const uint64_t s = static_cast<uint64_t>(start);
  const uint32_t kb = g.k / QW_BLOCK;
  const uint32_t nb = (g.n + QW_BLOCK - 1) / QW_BLOCK;
  uint8_t* b = g.arrays;
  auto put32 = [&](uint32_t array, uint32_t j, uint32_t v) {
    uint32_t* at = reinterpret_cast<uint32_t*>(b + off[array] + e * kElement[array]) + j;
    *at = v;
  };
  auto put64 = [&](uint32_t array, uint64_t v) {
    *reinterpret_cast<uint64_t*>(b + off[array] + e * kElement[array]) = v;
  };
  auto addr = [](const void* x) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x)); };
  put32(0, 0, g.n);
  put32(0, 1, rows);
  put32(0, 2, g.k);
  put64(1, addr(g.w) + static_cast<uint64_t>(e) * g.n * g.k);
  put64(2, g.k);
  put64(3, addr(g.a) + s * g.k);
  put64(4, g.k);
  put64(5, addr(g.w_scales) + 4 * static_cast<uint64_t>(e) * kb * nb);
  const uint32_t sfa[5] = {nb, kb, 1, nb, nb * kb};
  for (uint32_t j = 0; j < 5; ++j) put32(6, j, sfa[j]);
  put64(7, addr(g.a_scales) + 4 * s);
  const uint32_t sfb[5] = {rows, kb, 1, p.m_pad, p.m_pad * kb};
  for (uint32_t j = 0; j < 5; ++j) put32(8, j, sfb[j]);
  put64(9, addr(g.out) + 2 * s * g.out_stride);
  put64(10, g.out_stride);
}

}  // namespace q4k
