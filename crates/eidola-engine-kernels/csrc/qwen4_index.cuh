// The Qwen4 sparse-attention indexer's kernel bodies: the raw and compressed
// keys, the group scores, and the radix selection of the best groups. One
// source for the device and the host check, each bit-identical to
// `eidola-engine-model`'s `src/qwen4/attention.rs` (`attention_mix`'s key
// compression and scoring, `select_groups`, `selected_positions`), in
// `qwen4_ops.cuh`'s shapes and with its helpers.
#pragma once

#include "qwen4_index_abi.cuh"
#include "qwen4_ops.cuh"

namespace q4k {

// ---- the X region ----

DS_FN uint64_t index_block_base(uint32_t block, uint32_t layer, uint32_t layers,
                                uint32_t bs, uint32_t group, uint32_t dim) {
  return (static_cast<uint64_t>(block) * layers + layer) * (bs + bs / group) * dim;
}

// The row's block holding position `pos`, or −1 (the status raised).
DS_FN int32_t index_block(const int32_t* tables, uint32_t table_stride, uint32_t row,
                          uint32_t pos, uint32_t bs, uint32_t* status) {
  const int32_t b = tables[static_cast<uint64_t>(row) * table_stride + pos / bs];
  if (b < 0) ds::status_or(status, QW4_STATUS_BAD_INDEX);
  return b;
}

// ---- the keys ----

// Element `bx · 128 + t` of row `row`'s raw key.
DS_FN void index_raw_thread(const Qw4IndexKeyParams& p, uint32_t bx, uint32_t row, uint32_t t) {
  const uint32_t i = bx * kBlockThreads + t;
  if (row >= p.rows || i >= p.dim) return;
  const uint32_t pos = p.positions[row];
  if (pos == QW_NO_TARGET) return;
  const int32_t b = p.tables[static_cast<uint64_t>(row) * p.table_stride + pos / p.block_size];
  if (b < 0) {
    if (i == 0) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
    return;
  }
  const uint64_t at = index_block_base(static_cast<uint32_t>(b), p.layer, p.layers, p.block_size,
                                       p.group, p.dim) +
                      static_cast<uint64_t>(pos % p.block_size) * p.dim;
  p.x[at + i] = p.raw[static_cast<uint64_t>(row) * p.raw_stride + i];
}

// Row `row`'s group key, a thread's alone, when its position closes a group.
DS_FN void index_compress_thread(const Qw4IndexKeyParams& p, uint32_t row) {
  if (row >= p.rows) return;
  const uint32_t pos = p.positions[row];
  if (pos == QW_NO_TARGET || (pos + 1) % p.group != 0) return;
  const uint32_t first = pos + 1 - p.group;
  const int32_t b = index_block(p.tables, p.table_stride, row, first, p.block_size, p.status);
  if (b < 0) return;
  const uint64_t base = index_block_base(static_cast<uint32_t>(b), p.layer, p.layers,
                                         p.block_size, p.group, p.dim);
  const uint16_t* raw = p.x + base + static_cast<uint64_t>(first % p.block_size) * p.dim;
  const uint32_t n = p.dim;
  // The mean of the group's raw keys, then the norm's values in place.
  float v[QW4_INDEX_DIM_MAX];
  for (uint32_t i = 0; i < n; ++i) {
    float terms[QW4_INDEX_GROUP_MAX];
    for (uint32_t j = 0; j < p.group; ++j) terms[j] = value(raw[static_cast<uint64_t>(j) * n + i]);
    v[i] = ds::bf16_round(ds::pinned_sum(terms, p.group) / static_cast<float>(p.group));
  }
  const float r = ds::rms_factor(qwk::pinned_sum_sq(v, n), n, p.eps);
  for (uint32_t i = 0; i < n; ++i) v[i] = ds::rms_element(v[i], r, p.norm[i]);
  uint16_t* out = p.x + base + static_cast<uint64_t>(p.block_size) * n +
                  static_cast<uint64_t>(first % p.block_size / p.group) * n;
  const uint64_t at = static_cast<uint64_t>(first) * p.rotary;
  const uint32_t half = p.rotary / 2;
  for (uint32_t j = 0; j < n; ++j) {
    float y = v[j];
    if (j < p.rotary) {
      const float rot = j < half ? -v[j + half] : v[j - half];
      y = ds::bf16_round(ds::bf16_round(y * p.rope_cos[at + j]) +
                         ds::bf16_round(rot * p.rope_sin[at + j]));
    }
    out[j] = store(y);
  }
}

// ---- the scores ----

// Group `bx · 128 + t` of row `row`.
DS_FN void index_score_thread(const Qw4IndexScoreParams& p, uint32_t bx, uint32_t row,
                              uint32_t t) {
  if (row >= p.rows) return;
  const uint32_t g = bx * kBlockThreads + t;
  const uint32_t pos = p.positions[row];
  const uint32_t n = pos == QW_NO_TARGET ? 0 : (pos + 1) / p.group;
  if (g == 0 && n > p.score_stride) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
  if (g >= n || g >= p.score_stride) return;
  float* score = p.scores + static_cast<uint64_t>(row) * p.score_stride + g;
  const uint32_t first = g * p.group;
  const int32_t b = index_block(p.tables, p.table_stride, row, first, p.block_size, p.status);
  if (b < 0) {
    *score = 0.0f;
    return;
  }
  const uint16_t* key = p.x +
                        index_block_base(static_cast<uint32_t>(b), p.layer, p.layers,
                                         p.block_size, p.group, p.dim) +
                        static_cast<uint64_t>(p.block_size) * p.dim +
                        static_cast<uint64_t>(first % p.block_size / p.group) * p.dim;
  const uint16_t* q = p.q + static_cast<uint64_t>(row) * p.q_stride;
  float terms[QW4_INDEX_HEADS_MAX];
  for (uint32_t h = 0; h < p.heads; ++h) {
    const float d = qwk::pinned_dot_bf16(q + static_cast<uint64_t>(h) * p.dim, key, p.dim);
    terms[h] = d > 0.0f ? d : 0.0f;
  }
  *score = ds::pinned_sum(terms, p.heads) / p.root;
}

// ---- the selection ----

constexpr uint32_t kSelectThreads = 512;

// `f32::total_cmp`'s order as an unsigned integer.
DS_FN uint32_t order_key(float x) {
  const uint32_t b = ds::f32_bits(x);
  return b ^ ((b & 0x80000000u) != 0 ? 0xffffffffu : 0x80000000u);
}

struct SelectShared {
  uint32_t hist[256];
  // Per thread, over its run of groups: how many rank above the threshold and
  // how many equal it; then the same counts over the runs before it.
  uint32_t above[kSelectThreads];
  uint32_t ties[kSelectThreads];
  uint32_t prefix;
  uint32_t rest;
  uint32_t all;
  uint32_t total;
};

// Row `row`, one block. The threshold is the `budget`-th best key, found a
// byte at a time from the top over the keys that share the bytes found so far;
// every group above it is selected, and the first `rest` in group order that
// equal it.
template <class P>
DS_DEV void index_select_block(const Qw4IndexSelectParams& p, uint32_t row, const P& par,
                               SelectShared& sh) {
  if (row >= p.rows) return;
  const uint32_t pos = p.positions[row];
  const uint32_t whole = pos == QW_NO_TARGET ? 0 : (pos + 1) / p.group;
  const bool fits = p.budget < p.list_stride && whole <= p.score_stride;
  const uint32_t n = fits ? whole : 0;
  const uint32_t open = fits && pos != QW_NO_TARGET && (pos + 1) % p.group != 0 ? 1 : 0;
  const float* scores = p.scores + static_cast<uint64_t>(row) * p.score_stride;
  const uint32_t T = kSelectThreads;
  par.run([&](uint32_t t) {
    if (t == 0) {
      if (!fits) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
      sh.all = n <= p.budget ? 1u : 0u;
      sh.prefix = 0;
      sh.rest = p.budget;
    }
  });
  if (sh.all == 0) {
    for (uint32_t pass = 0; pass < 4; ++pass) {
      const uint32_t shift = 24 - 8 * pass;
      par.run([&](uint32_t t) {
        if (t < 256) sh.hist[t] = 0;
      });
      const uint32_t prefix = sh.prefix;
      par.run([&](uint32_t t) {
        for (uint32_t i = t; i < n; i += T) {
          const uint32_t k = order_key(scores[i]);
          if (pass == 0 || k >> (shift + 8) == prefix) ds::count_add(&sh.hist[(k >> shift) & 255u], 1);
        }
      });
      par.run([&](uint32_t t) {
        if (t != 0) return;
        uint32_t above = 0;
        for (uint32_t b = 256; b-- > 0;) {
          if (above + sh.hist[b] >= sh.rest) {
            sh.prefix = sh.prefix << 8 | b;
            sh.rest -= above;
            break;
          }
          above += sh.hist[b];
        }
      });
    }
  }
  const bool all = sh.all != 0;
  const uint32_t threshold = sh.prefix;
  const uint32_t take_ties = all ? 0 : sh.rest;
  const uint32_t run = (n + T - 1) / T;
  par.run([&](uint32_t t) {
    const uint64_t lo = static_cast<uint64_t>(t) * run;
    uint32_t above = 0, ties = 0;
    for (uint64_t i = lo; i < lo + run && i < n; ++i) {
      const uint32_t k = order_key(scores[i]);
      if (all || k > threshold) {
        ++above;
      } else if (k == threshold) {
        ++ties;
      }
    }
    sh.above[t] = above;
    sh.ties[t] = ties;
  });
  par.run([&](uint32_t t) {
    if (t != 0) return;
    uint32_t above = 0, ties = 0;
    for (uint32_t u = 0; u < T; ++u) {
      const uint32_t a = sh.above[u], e = sh.ties[u];
      sh.above[u] = above;
      sh.ties[u] = ties;
      above += a;
      ties += e;
    }
    sh.total = above + ds::min_u32(ties, take_ties);
  });
  int32_t* list = p.groups + static_cast<uint64_t>(row) * p.list_stride;
  par.run([&](uint32_t t) {
    uint32_t ties = sh.ties[t];
    uint32_t at = sh.above[t] + ds::min_u32(ties, take_ties);
    const uint64_t lo = static_cast<uint64_t>(t) * run;
    for (uint64_t i = lo; i < lo + run && i < n; ++i) {
      const uint32_t k = order_key(scores[i]);
      const bool take = all || k > threshold || (k == threshold && ties < take_ties);
      if (!all && k == threshold) ++ties;
      if (take) list[at++] = static_cast<int32_t>(i);
    }
  });
  const uint32_t total = sh.total;
  par.run([&](uint32_t t) {
    if (t == 0) {
      if (open != 0) list[total] = static_cast<int32_t>(n);
      p.counts[row] = total + open;
    }
    for (uint32_t i = total + open + t; i < p.list_stride; i += T) list[i] = -1;
  });
}

// ---- the keys a selection names ----

// The keys row `list` (its `count` groups) names for a query at entry `t`, or
// 0 when the list is not one the selection writes. Groups strictly ascending,
// the last at most `t`, leave every group but the last whole.
DS_FN uint32_t list_keys(const int32_t* list, uint32_t count, uint32_t list_stride, uint32_t t,
                         uint32_t group) {
  if (count == 0 || count > list_stride) return 0;
  int64_t prev = -1;
  for (uint32_t e = 0; e < count; ++e) {
    const int32_t gid = list[e];
    if (gid <= prev) return 0;
    const uint64_t first = static_cast<uint64_t>(gid) * group;
    if (first > t) return 0;
    prev = gid;
  }
  const uint64_t tail = static_cast<uint64_t>(t) + 1 - static_cast<uint64_t>(prev) * group;
  return (count - 1) * group + static_cast<uint32_t>(tail < group ? tail : group);
}

// The storage position of key `i` of `list`.
DS_FN uint32_t list_position(const int32_t* list, uint32_t i, uint32_t group, uint32_t key_off) {
  return static_cast<uint32_t>(list[i / group]) * group + i % group + key_off;
}

// The pool block and offset within it of storage position `pos` through the
// row's `table`, or false where the table does not map it.
DS_FN bool list_place(const int32_t* table, uint32_t table_stride, uint32_t unit, uint32_t bs,
                      uint32_t pos, uint32_t* block, uint32_t* offset) {
  const uint32_t j = pos / unit;
  if (j >= table_stride || table[j] < 0) return false;
  const uint32_t u = static_cast<uint32_t>(table[j]);
  const uint32_t per = bs / unit;
  *block = u / per;
  *offset = (u % per) * unit + pos % unit;
  return true;
}

struct ListAttnShared {
  float m;
  float denom;
  uint32_t keys;
  uint32_t bad;
};

// Key `i`'s K (or V, with `values`) of KV head `g` of the row's list.
DS_FN const uint16_t* list_kv(const Qw4AttendListParams& p, const int32_t* list,
                              const int32_t* table, uint32_t i, uint32_t g, bool values) {
  uint32_t block = 0;
  uint32_t offset = 0;
  list_place(table, p.table_stride, p.unit, p.block_size,
             list_position(list, i, p.group, p.key_off), &block, &offset);
  const uint32_t width = p.kv_heads * p.head_dim;
  return p.pool + qwk::kv_block_base(block, p.layer, p.layers, p.block_size, width) +
         (values ? static_cast<uint64_t>(p.block_size) * width : 0) +
         static_cast<uint64_t>(offset) * width + static_cast<uint64_t>(g) * p.head_dim;
}

// Block (row, query head): `qwk::attn_block` over the keys the row's
// selection names.
template <class P>
DS_DEV void attend_list_block(const Qw4AttendListParams& p, uint32_t row, uint32_t head,
                              const P& par, ListAttnShared& sh) {
  const uint32_t g = head / (p.q_heads / p.kv_heads);
  const int32_t* list = p.groups + static_cast<uint64_t>(row) * p.list_stride;
  const int32_t* table = p.tables + static_cast<uint64_t>(row) * p.table_stride;
  const uint16_t* q = p.q + static_cast<uint64_t>(row) * p.q_stride +
                      static_cast<uint64_t>(head) * p.q_head_stride;
  float* s = p.scores + (static_cast<uint64_t>(row) * p.q_heads + head) * p.score_stride;
  const uint32_t threads = kElementThreads;
  par.run([&](uint32_t t) {
    if (t == 0) {
      const uint32_t keys = list_keys(list, p.counts[row], p.list_stride, p.entries[row], p.group);
      sh.keys = keys <= p.score_stride ? keys : 0;
      sh.bad = sh.keys == 0 ? 1u : 0u;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < sh.keys; i += threads) {
      uint32_t block = 0;
      uint32_t offset = 0;
      if (!list_place(table, p.table_stride, p.unit, p.block_size,
                      list_position(list, i, p.group, p.key_off), &block, &offset)) {
        sh.bad = 1u;
      }
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0 && sh.bad != 0) {
      sh.keys = 0;
      ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
    }
  });
  const uint32_t& visible = sh.keys;
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < visible; i += threads) {
      s[i] = qwk::pinned_dot_bf16(q, list_kv(p, list, table, i, g, false), p.head_dim) * p.scale;
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0) {
      float m = -ds::f32_from_bits(0x7f800000u);
      for (uint32_t i = 0; i < visible; ++i) m = ds::max32(m, s[i]);
      sh.m = m;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < visible; i += threads) s[i] = ds::exp32(s[i] - sh.m);
  });
  par.run([&](uint32_t t) {
    if (t == 0) {
      float d = 0.0f;
      for (uint32_t i = 0; i < visible; ++i) d = d + s[i];
      sh.denom = d;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < visible; i += threads) s[i] = s[i] / sh.denom;
  });
  par.run([&](uint32_t t) {
    if (t >= p.head_dim) return;
    float o = 0.0f;
    for (uint32_t i = 0; i < visible; ++i) {
      o = o + s[i] * ds::bf16_value(list_kv(p, list, table, i, g, true)[t]);
    }
    p.out[static_cast<uint64_t>(row) * p.out_stride + static_cast<uint64_t>(head) * p.head_dim +
          t] = ds::bf16_store(ds::bf16_round(o));
  });
}

struct ListPagesShared {
  uint32_t pages;
  uint32_t bad;
};

// Block `row`: the row's pages into the plan's page list.
template <class P>
DS_DEV void list_pages_block(const Qw4ListPagesParams& p, uint32_t row, const P& par,
                             ListPagesShared& sh) {
  const int32_t* list = p.groups + static_cast<uint64_t>(row) * p.list_stride;
  const int32_t* table = p.tables + static_cast<uint64_t>(row) * p.table_stride;
  const uint32_t threads = kBlockThreads;
  par.run([&](uint32_t t) {
    if (t == 0) {
      const uint32_t keys = list_keys(list, p.counts[row], p.list_stride, p.entries[row], p.group);
      const uint32_t pages = (keys + p.page_size - 1) / p.page_size;
      const bool fits = keys > 0 && p.indptr[row + 1] >= p.indptr[row] &&
                        p.indptr[row + 1] - p.indptr[row] == pages;
      sh.pages = fits ? pages : 0;
      sh.bad = fits ? 0u : 1u;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t k = t; k < sh.pages; k += threads) {
      uint32_t block = 0;
      uint32_t offset = 0;
      if (!list_place(table, p.table_stride, p.unit, p.block_size,
                      list_position(list, k * p.page_size, p.group, p.key_off), &block,
                      &offset)) {
        sh.bad = 1u;
      }
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0 && sh.bad != 0) {
      sh.pages = 0;
      ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
    }
  });
  par.run([&](uint32_t t) {
    uint32_t* out = p.indices + p.indptr[row];
    for (uint32_t k = t; k < sh.pages; k += threads) {
      uint32_t block = 0;
      uint32_t offset = 0;
      list_place(table, p.table_stride, p.unit, p.block_size,
                 list_position(list, k * p.page_size, p.group, p.key_off), &block, &offset);
      const uint64_t row0 =
          static_cast<uint64_t>(block) * p.layers * 2u * p.block_size + offset;
      out[k] = static_cast<uint32_t>(row0 / p.page_size);
    }
  });
}

}  // namespace q4k
