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
  const float conv = ds::bf16_round(ds::silu32(ds::bf16_round(acc)));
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

// ---- the mixer's bottleneck activations (`mix` steps 2 and 5) ----

// Column `bx · 256 + t` of `[a ‖ β]` for row `row`.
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
    p.a[static_cast<uint64_t>(row) * p.a_stride + col] = store(ds::bf16_round(ds::silu32(q)));
  } else {
    p.beta[static_cast<uint64_t>(row) * p.beta_stride + (col - p.rank)] =
        store(ds::bf16_round(2.0f * ds::bf16_round(ds::sigmoid32(q))));
  }
}

// ---- the mixer's block input (`mix` steps 3 and 4) ----

// Element `bx · 256 + t` of row `row`'s block input.
DS_FN void mix_out_thread(const Qw4MixOutParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t i = bx * kElementThreads + t;
  if (row >= p.rows || i >= p.hidden) return;
  float terms[QW4_STREAMS_MAX];
  for (uint32_t s = 0; s < p.streams; ++s) {
    const uint64_t at = static_cast<uint64_t>(s) * p.hidden + i;
    const float m = ds::bf16_round(ds::sigmoid32(value(p.u[static_cast<uint64_t>(row) * p.u_stride + at])));
    terms[s] = ds::bf16_round(m * value(p.hn[static_cast<uint64_t>(row) * p.hn_stride + at]));
  }
  p.x[static_cast<uint64_t>(row) * p.x_stride + i] =
      store(ds::bf16_round(ds::pinned_sum(terms, p.streams) / static_cast<float>(p.streams)));
}

// ---- the DeltaNet's gated norm with a sigmoid gate (`deltanet::gated_norm_with`) ----

// `qwk::dn_norm_item` with `σ(z)` in place of `silu(z)`: a warp a (row, head),
// the head's outputs staged in shared memory, the 16 serial lanes reading
// them there.
DS_FN uint16_t dn_norm_value(float o, float r, float w, uint16_t zb) {
  const float n = ds::bf16_round(w * ds::bf16_round(o * r));
  return store(ds::bf16_round(n * ds::sigmoid32(value(zb))));
}

template <class P>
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
      if (i < vd) out[i] = dn_norm_value(sh.o[i], r, w[c], zb[c]);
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
