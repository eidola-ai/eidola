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

// A block a row, thread `t` expert `t`; the experts in groups of 32 for the
// selection.
constexpr uint32_t kRouteThreads = 256;
constexpr uint32_t kRouteGroup = 32;
constexpr uint32_t kRouteGroups = kRouteThreads / kRouteGroup;
static_assert(kRouteThreads >= QW4_EXPERTS_MAX, "an expert a thread");
static_assert(QW4_TOP_K_MAX <= kRouteGroup, "a group's candidates within it");

struct RouteShared {
  float prob[QW4_EXPERTS_MAX];
  // Each expert's place in the selection order (`sort_key`).
  uint64_t sort[QW4_EXPERTS_MAX];
  // Each group's candidates' keys and experts, by their rank in the group.
  uint64_t cand[kRouteGroups * QW4_TOP_K_MAX];
  uint32_t cand_e[kRouteGroups * QW4_TOP_K_MAX];
  float m[16];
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

// Row `row`, one block. Each step is the serial router's, spread over the
// block:
//
// - the logits, and lane `j < 16` the maximum of the logits `≡ j (mod 16)`;
// - every thread the block's maximum from the lanes' (in an order of its own:
//   the maximum of a set is one value but for the sign of a zero, and
//   `l − ±0` differs only at `l = −0`, where both exponentials are 1), then
//   its expert's exponential;
// - the normaliser in the pinned order itself: lane `j < 16` summing the terms
//   `≡ j (mod 16)`, one thread the tail;
// - every thread the halving tree over the lanes (the same additions in the
//   same order), the tail, and its expert's probability and sort key;
// - each expert's rank among its group of 32 in the order the serial picks
//   them in (`sort_key`), the group's first `k` its candidates: every expert
//   of the top `k` is among its group's first `k`;
// - each candidate's rank among the candidates, which for a candidate of the
//   top `k` is its rank among every expert (each expert above it is of the
//   top `k`, so a candidate), and for any other at least `k`; the top `k`
//   written;
// - thread `j < k` weight `j`.
template <class P>
DS_DEV void route_block(const Qw4RouteParams& p, uint32_t row, const P& par, RouteShared& sh) {
  if (row >= p.rows) return;
  const uint16_t* l = p.logits + static_cast<uint64_t>(row) * p.logits_stride;
  const uint32_t n = p.num_experts;
  const uint32_t k = p.top_k;
  const float neg_inf = ds::f32_from_bits(0xff800000u);
  par.run([&](uint32_t t) {
    if (t < n) sh.prob[t] = value(l[t]);
  });
  par.run([&](uint32_t t) {
    if (t >= 16) return;
    float m = neg_inf;
    for (uint32_t e = t; e < n; e += 16) m = ds::max32(m, sh.prob[e]);
    sh.m[t] = m;
  });
  par.run([&](uint32_t t) {
    float m4[4];
    for (uint32_t c = 0; c < 4; ++c) m4[c] = sh.m[c];
    for (uint32_t u = 4; u < 16; u += 4) {
      for (uint32_t c = 0; c < 4; ++c) m4[c] = ds::max32(m4[c], sh.m[u + c]);
    }
    const float m = ds::max32(ds::max32(m4[0], m4[1]), ds::max32(m4[2], m4[3]));
    if (t < n) sh.prob[t] = ds::exp32(sh.prob[t] - m);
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
    if (t < n) {
      sh.prob[t] = sh.prob[t] / s;
      sh.sort[t] = sort_key(sh.prob[t], t);
    }
  });
  par.run([&](uint32_t t) {
    if (t >= n) return;
    const uint64_t key = sh.sort[t];
    const uint32_t g0 = t / kRouteGroup * kRouteGroup;
    const uint32_t g1 = ds::min_u32(g0 + kRouteGroup, n);
    uint32_t r = 0;
    for (uint32_t f = g0; f < g1; ++f) r += sh.sort[f] > key ? 1u : 0u;
    if (r < k) {
      sh.cand[t / kRouteGroup * QW4_TOP_K_MAX + r] = key;
      sh.cand_e[t / kRouteGroup * QW4_TOP_K_MAX + r] = t;
    }
  });
  int32_t* experts = p.experts + static_cast<uint64_t>(row) * p.top_k;
  const uint32_t groups = (n + kRouteGroup - 1) / kRouteGroup;
  par.run([&](uint32_t t) {
    // Candidate `t`: rank `t % k` of group `t / k`, which a group of fewer
    // experts than `k` may not have.
    const uint32_t g = t / k;
    const uint32_t i = t % k;
    if (g >= groups || g * kRouteGroup + i >= n) return;
    const uint64_t key = sh.cand[g * QW4_TOP_K_MAX + i];
    uint32_t r = 0;
    for (uint32_t c = 0; c < groups; ++c) {
      const uint32_t size = ds::min_u32(ds::min_u32(n - c * kRouteGroup, kRouteGroup), k);
      for (uint32_t j = 0; j < size; ++j) r += sh.cand[c * QW4_TOP_K_MAX + j] > key ? 1u : 0u;
    }
    if (r < k) {
      sh.top[r] = sh.prob[sh.cand_e[g * QW4_TOP_K_MAX + i]];
      experts[r] = static_cast<int32_t>(sh.cand_e[g * QW4_TOP_K_MAX + i]);
    }
  });
  par.run([&](uint32_t t) {
    if (t >= k) return;
    float* weights = p.weights + static_cast<uint64_t>(row) * p.top_k;
    const float d = p.norm_topk != 0 ? ds::pinned_sum(sh.top, k) : 1.0f;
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
template <bool kFast, class P>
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
      const uint32_t h = store(ds::bf16_round(silu_r<kFast>(g) * u));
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

// A block a row's streams `≡ x (mod gx)`, for the grid's `(gx, rows)`: the
// block output computed once a block, then each of its streams combined and
// normalised in turn.
constexpr uint32_t kFinalizeThreads = 512;
static_assert(QW4_TOP_K_MAX == 16, "a row's ranks one chunk of the pinned order");

struct FinalizeShared {
  // Rank `j`'s row of the experts' outputs as an offset into `y`, row 0 for a
  // rank past `k` or a pair out of range; whether the pair is in range.
  uint64_t yoff[QW4_TOP_K_MAX];
  uint32_t ok[QW4_TOP_K_MAX];
  float w[QW4_TOP_K_MAX];
  float sigma;
  float beta[QW4_STREAMS_MAX];
  uint16_t y[QW4_HIDDEN_MAX];
  // A stream's row of `h`, then its new row.
  uint16_t row[QW4_HIDDEN_MAX];
  float norm[QW4_HIDDEN_MAX];
  float lanes[16];
  float tail;
  float r;
};

// Elements a thread loads before it stores any: each phase reads global memory
// once, so a row costs one round trip a phase rather than one an element.
constexpr uint32_t kFinalizeBatch = 8;
static_assert(kFinalizeBatch * kFinalizeThreads >= QW4_HIDDEN_MAX, "a row in one batch");
// Elements whose experts' outputs a thread gathers at once (a word per rank each).
constexpr uint32_t kFinalizeTerms = 2;

// Thread `t`'s part of the row's pair table (`yoff`, `ok`, `w`), the shared
// expert's gate `sigma` and the streams' weights `beta`, into `sh`.
template <class Sh>
DS_FN void finalize_table(const Qw4MoeFinalizeParams& p, uint32_t row, uint32_t t, Sh& sh) {
  const uint32_t k = p.top_k;
  const uint64_t pair0 = static_cast<uint64_t>(row) * k;
  if (t < QW4_TOP_K_MAX) {
    const bool live = t < k;
    const uint32_t src = live ? static_cast<uint32_t>(p.row_of[pair0 + t]) : 0;
    if (live && src >= p.m_pad) ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
    const bool ok = live && src < p.m_pad;
    sh.ok[t] = ok ? 1u : 0u;
    sh.yoff[t] = static_cast<uint64_t>(ok ? src : 0) * p.y_stride;
    sh.w[t] = live ? p.weights[pair0 + t] : 0.0f;
  } else if (t == QW4_TOP_K_MAX) {
    sh.sigma = ds::bf16_round(
        ds::sigmoid32(value(p.gate[static_cast<uint64_t>(row) * p.gate_stride])));
  } else if (t < QW4_TOP_K_MAX + 1 + p.streams) {
    const uint32_t s = t - QW4_TOP_K_MAX - 1;
    sh.beta[s] = value(p.beta[static_cast<uint64_t>(row) * p.beta_stride + s]);
  }
}

// Thread `t` of `T`'s elements of the row's block output into `sh.y`: element
// `i`'s `bf16(Σ_j bf16(y_j · w_j))` (`pinned_sum`'s order from +0) and
// `bf16(routed + bf16(σ · z))`, after `finalize_table`. The experts' outputs
// are read four ranks at a time, a rank past `k` reading row 0, whose value the
// sum skips.
template <uint32_t T, class Sh>
DS_DEV void finalize_gather(const Qw4MoeFinalizeParams& p, uint32_t row, uint32_t t, Sh& sh) {
  const uint32_t n = p.hidden;
  const uint32_t k = p.top_k;
  const uint16_t* z = p.z + static_cast<uint64_t>(row) * p.z_stride;
  for (uint32_t i0 = t; i0 < n; i0 += T * kFinalizeTerms) {
    uint16_t yv[kFinalizeTerms][QW4_TOP_K_MAX];
    uint16_t zv[kFinalizeTerms];
    for (uint32_t b = 0; b < kFinalizeTerms; ++b) zv[b] = z[ds::min_u32(i0 + b * T, n - 1)];
    for (uint32_t c = 0; c < QW4_TOP_K_MAX; c += 4) {
      if (c != 0 && c >= k) {
        for (uint32_t j = c; j < c + 4; ++j) {
          for (uint32_t b = 0; b < kFinalizeTerms; ++b) yv[b][j] = 0;
        }
        continue;
      }
      for (uint32_t j = c; j < c + 4; ++j) {
        const uint16_t* y = p.y + sh.yoff[j];
        for (uint32_t b = 0; b < kFinalizeTerms; ++b) {
          yv[b][j] = y[ds::min_u32(i0 + b * T, n - 1)];
        }
      }
    }
    for (uint32_t b = 0; b < kFinalizeTerms; ++b) {
      const uint32_t i = i0 + b * T;
      if (i >= n) continue;
      float terms[QW4_TOP_K_MAX];
      for (uint32_t j = 0; j < QW4_TOP_K_MAX; ++j) {
        const float y = sh.ok[j] != 0 ? value(yv[b][j]) : 0.0f;
        terms[j] = j < k ? ds::bf16_round(y * sh.w[j]) : 0.0f;
      }
      const float routed = ds::bf16_round(pinned_sum_16(terms, k));
      sh.y[i] = store(ds::bf16_round(routed + ds::bf16_round(sh.sigma * value(zv[b]))));
    }
  }
}

// Streams `x, x + gx, …` of row `row`: `mix_in_block` of each with the block
// output the experts' (`finalize_gather`).
template <class P>
DS_DEV void moe_finalize_block(const Qw4MoeFinalizeParams& p, uint32_t x, uint32_t gx,
                               uint32_t row, const P& par, FinalizeShared& sh) {
  const uint32_t n = p.hidden;
  constexpr uint32_t T = kFinalizeThreads;
  uint16_t* hrow = p.h + static_cast<uint64_t>(row) * p.h_stride;
  // A stream's row of `h` and its norm's weights into `sh`.
  const auto stage = [&](uint32_t t, uint32_t s) {
    const uint16_t* h = hrow + static_cast<uint64_t>(s) * n;
    const float* norm = p.norm + static_cast<uint64_t>(s) * n;
    uint16_t hv[kFinalizeBatch];
    float nv[kFinalizeBatch];
    for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
      // Past the row a lane reloads the last element, and stores nothing.
      const uint32_t i = ds::min_u32(t + b * T, n - 1);
      hv[b] = h[i];
      nv[b] = p.hn != nullptr ? norm[i] : 0.0f;
    }
    for (uint32_t b = 0; b < kFinalizeBatch; ++b) {
      const uint32_t i = t + b * T;
      if (i >= n) continue;
      sh.row[i] = hv[b];
      sh.norm[i] = nv[b];
    }
  };
  par.run([&](uint32_t t) {
    finalize_table(p, row, t, sh);
    if (x < p.streams) stage(t, x);
  });
  par.run([&](uint32_t t) { finalize_gather<T>(p, row, t, sh); });
  for (uint32_t s = x; s < p.streams; s += gx) {
    if (s != x) par.run([&](uint32_t t) { stage(t, s); });
    par.run([&](uint32_t t) {
      const float beta = sh.beta[s];
      for (uint32_t i = t; i < n; i += T) {
        sh.row[i] =
            store(ds::bf16_round(value(sh.row[i]) + ds::bf16_round(value(sh.y[i]) * beta)));
      }
    });
    if (p.hn != nullptr) {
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
    }
    par.run([&](uint32_t t) {
      uint16_t* h = hrow + static_cast<uint64_t>(s) * n;
      uint16_t* hn = p.hn != nullptr
                         ? p.hn + static_cast<uint64_t>(row) * p.hn_stride + static_cast<uint64_t>(s) * n
                         : nullptr;
      for (uint32_t i = t; i < n; i += T) {
        h[i] = sh.row[i];
        if (hn != nullptr) hn[i] = store(ds::rms_element(value(sh.row[i]), sh.r, sh.norm[i]));
      }
    });
  }
}

// ---- the block output's sum and the next norm at many rows ----

struct FinalizeRowsShared {
  uint64_t yoff[QW4_TOP_K_MAX];
  uint32_t ok[QW4_TOP_K_MAX];
  float w[QW4_TOP_K_MAX];
  float sigma;
  float beta[QW4_STREAMS_MAX];
  uint16_t y[QW4_HIDDEN_MAX];
  float lanes[QW4_STREAMS_MAX][16];
  float tail[QW4_STREAMS_MAX];
  float r[QW4_STREAMS_MAX];
};

// Threads of a block of the many-row form, a row each.
constexpr uint32_t kFinalizeRowsThreads = kBlockThreads;
static_assert(QW4_STREAMS_MAX * 16 <= kFinalizeRowsThreads, "a half-warp a stream");

// `moe_finalize_block`'s bits for every stream of row `row` in one block: the
// row's block output gathered once into `sh.y`; then a half-warp a stream,
// lane `l < 16` combining the stream's elements `i ≡ l (mod 16)` of the full
// chunks in ascending order (lane 0 then the tail) and adding each square to
// its pinned lane's sum (the tail's to the tail's) as it goes, as
// `mix_in_rows`; the streams' factors; and every thread writing the norm of
// all the streams' elements from the rows written before the barrier.
template <class P>
DS_DEV void moe_finalize_rows(const Qw4MoeFinalizeParams& p, uint32_t row, const P& par,
                              FinalizeRowsShared& sh) {
  const uint32_t n = p.hidden;
  const uint32_t full = n & ~15u;
  constexpr uint32_t T = kFinalizeRowsThreads;
  uint16_t* hrow = p.h + static_cast<uint64_t>(row) * p.h_stride;
  const bool norm = p.hn != nullptr;
  par.run([&](uint32_t t) { finalize_table(p, row, t, sh); });
  par.run([&](uint32_t t) { finalize_gather<T>(p, row, t, sh); });
  par.run([&](uint32_t t) {
    const uint32_t s = t / 16;
    const uint32_t l = t % 16;
    if (s >= p.streams) return;
    uint16_t* h = hrow + static_cast<uint64_t>(s) * n;
    const float beta = sh.beta[s];
    const uint32_t mine = full / 16 + (l == 0 ? n - full : 0);
    float acc = 0.0f;
    float tail = 0.0f;
    for (uint32_t k0 = 0; k0 < mine; k0 += kMixBatch) {
      // Past its share a lane reads its last element again, and stores nothing.
      uint32_t at[kMixBatch];
      uint16_t x[kMixBatch];
      for (uint32_t b = 0; b < kMixBatch; ++b) {
        at[b] = mix_rows_element(ds::min_u32(k0 + b, mine - 1), l, full);
        x[b] = h[at[b]];
      }
      for (uint32_t b = 0; b < kMixBatch; ++b) {
        if (k0 + b >= mine) continue;
        x[b] = store(ds::bf16_round(value(x[b]) + ds::bf16_round(value(sh.y[at[b]]) * beta)));
        h[at[b]] = x[b];
        const float v = value(x[b]);
        if (k0 + b < full / 16) {
          acc = acc + v * v;
        } else {
          tail = tail + v * v;
        }
      }
    }
    sh.lanes[s][l] = acc;
    if (l == 0) sh.tail[s] = tail;
  });
  if (!norm) return;
  par.run([&](uint32_t t) {
    if (t < p.streams) sh.r[t] = ds::rms_factor(unit_reduce(sh.lanes[t], sh.tail[t]), n, p.eps);
  });
  par.run([&](uint32_t t) {
    uint16_t* hn = p.hn + static_cast<uint64_t>(row) * p.hn_stride;
    for (uint32_t s = 0; s < p.streams; ++s) {
      const uint64_t w0 = static_cast<uint64_t>(s) * n;
      for (uint32_t i = t; i < n; i += T) {
        hn[w0 + i] = store(ds::rms_element(value(hrow[w0 + i]), sh.r[s], p.norm[w0 + i]));
      }
    }
  });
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
