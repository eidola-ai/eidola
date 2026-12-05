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

// Table `table`'s block holding position `pos`, or −1 (the status raised).
DS_FN int32_t index_block(const int32_t* tables, uint32_t table_stride, uint32_t table,
                          uint32_t pos, uint32_t bs, uint32_t* status) {
  const int32_t b = tables[static_cast<uint64_t>(table) * table_stride + pos / bs];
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
  const int32_t b =
      p.tables[static_cast<uint64_t>(p.row_table[row]) * p.table_stride + pos / p.block_size];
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
  const int32_t b = index_block(p.tables, p.table_stride, p.row_table[row], first, p.block_size,
                                p.status);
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

// A block of 256 threads scores `16 · B` groups a pass, `B = min(4, 16 /
// heads)`: thread (slot, `j < 16`) takes groups `slot`, `slot + 16`, … of the
// pass, every head of each, lane `j` of a (group, head) summing the products
// `≡ j (mod 16)` of the full 16-wide chunks (`tensor::dot`'s lanes) and lane 0
// the tail; then each (group, head) the pinned tree over its lanes, and each
// group its heads in the pinned order. A thread reads its groups' table
// entries together and then their keys together, so a pass costs two round
// trips to memory whatever `B`; the query, one per row, is staged once. Block
// `bx` of `ctas` takes the row's passes `bx`, `bx + ctas`, ….
constexpr uint32_t kScoreThreads = 256;
// Groups a thread holds in one pass.
constexpr uint32_t kScoreBatch = 4;
// A lane's elements of a key's full chunks.
constexpr uint32_t kScoreLane = QW4_INDEX_DIM_MAX / 16;
static_assert(QW4_INDEX_HEADS_MAX <= 16, "a pass's (group, head) pairs one a thread");

DS_FN uint32_t score_batch(uint32_t heads) {
  const uint32_t b = 16 / heads;
  return b < kScoreBatch ? b : kScoreBatch;
}

struct ScoreShared {
  uint16_t q[QW4_INDEX_HEADS_MAX * QW4_INDEX_DIM_MAX];
  // Pair `(16 · b + slot) · heads + h`'s lanes, tail and term.
  float acc[16 * 16 * 16];
  float tail[16 * 16];
  float term[16 * 16];
  int32_t block[16 * kScoreBatch];
};

// Group `g`'s compressed key, in its table's block `b`.
DS_FN const uint16_t* score_key(const Qw4IndexScoreParams& p, int32_t b, uint32_t g) {
  const uint32_t at = g * p.group;
  return p.x +
         index_block_base(static_cast<uint32_t>(b), p.layer, p.layers, p.block_size, p.group,
                          p.dim) +
         static_cast<uint64_t>(p.block_size) * p.dim +
         static_cast<uint64_t>(at % p.block_size / p.group) * p.dim;
}

template <class P>
DS_DEV void index_score_block(const Qw4IndexScoreParams& p, uint32_t bx, uint32_t ctas,
                              uint32_t row, const P& par, ScoreShared& sh) {
  if (row >= p.rows) return;
  const uint32_t pos = p.positions[row];
  const uint32_t n = pos == QW_NO_TARGET ? 0 : (pos + 1) / p.group;
  const uint32_t heads = p.heads;
  const uint32_t batch = score_batch(heads);
  const uint32_t per = 16 * batch;
  const uint32_t limit = ds::min_u32(n, p.score_stride);
  const uint32_t full = p.dim & ~15u;
  const uint16_t* q = p.q + static_cast<uint64_t>(row) * p.q_stride;
  par.run([&](uint32_t t) {
    if (bx == 0 && t == 0 && n > p.score_stride) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
  });
  // A dense row: its complete groups fit the budget, so the selection takes them all
  // without reading a score (`index_select_block`).
  if (n <= p.budget) return;
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < heads * p.dim; i += kScoreThreads) {
      sh.q[i / p.dim * QW4_INDEX_DIM_MAX + i % p.dim] = q[i];
    }
  });
  for (uint32_t first = bx * per; first < limit; first += ctas * per) {
    par.run([&](uint32_t t) {
      const uint32_t slot = t / 16;
      const uint32_t j = t % 16;
      int32_t blocks[kScoreBatch];
      for (uint32_t b = 0; b < kScoreBatch; ++b) {
        const uint32_t g = first + 16 * b + slot;
        blocks[b] = -1;
        if (b < batch && g < limit) {
          blocks[b] = p.tables[static_cast<uint64_t>(p.row_table[row]) * p.table_stride +
                               g * p.group / p.block_size];
        }
      }
      uint16_t key[kScoreBatch][kScoreLane];
      for (uint32_t b = 0; b < kScoreBatch; ++b) {
        const uint32_t g = first + 16 * b + slot;
        if (b >= batch || g >= limit) continue;
        if (j == 0) {
          sh.block[16 * b + slot] = blocks[b];
          if (blocks[b] < 0) ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
        }
        if (blocks[b] < 0) continue;
        const uint16_t* k = score_key(p, blocks[b], g);
        for (uint32_t m = 0; m < kScoreLane; ++m) {
          if (j + 16 * m < full) key[b][m] = k[j + 16 * m];
        }
      }
      for (uint32_t b = 0; b < kScoreBatch; ++b) {
        const uint32_t g = first + 16 * b + slot;
        if (b >= batch || g >= limit || blocks[b] < 0) continue;
        const uint32_t pair0 = (16 * b + slot) * heads;
        for (uint32_t h = 0; h < heads; ++h) {
          const uint16_t* qh = sh.q + h * QW4_INDEX_DIM_MAX;
          float acc = 0.0f;
          for (uint32_t m = 0; m < kScoreLane; ++m) {
            const uint32_t i = j + 16 * m;
            if (i < full) acc = acc + qwk::bf16_in(qh, i) * ds::bf16_value(key[b][m]);
          }
          sh.acc[(pair0 + h) * 16 + j] = acc;
          if (j == 0) {
            const uint16_t* k = score_key(p, blocks[b], g);
            float tail = 0.0f;
            for (uint32_t i = full; i < p.dim; ++i) {
              tail = tail + qwk::bf16_in(qh, i) * qwk::bf16_in(k, i);
            }
            sh.tail[pair0 + h] = tail;
          }
        }
      }
    });
    par.run([&](uint32_t t) {
      if (t >= per * heads) return;
      const uint32_t gs = t / heads;
      if (first + gs >= limit || sh.block[gs] < 0) return;
      float acc[16];
      for (uint32_t j = 0; j < 16; ++j) acc[j] = sh.acc[t * 16 + j];
      const float d = ds::pinned_reduce(acc, sh.tail[t]);
      sh.term[t] = d > 0.0f ? d : 0.0f;
    });
    par.run([&](uint32_t t) {
      const uint32_t g = first + t;
      if (t >= per || g >= limit) return;
      float* score = p.scores + static_cast<uint64_t>(row) * p.score_stride + g;
      *score = sh.block[t] < 0 ? 0.0f : ds::pinned_sum(sh.term + t * heads, heads) / p.root;
    });
  }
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
  // Each bucket's count with every bucket above it, a halving scan's two
  // buffers.
  uint32_t from[2][256];
  // Per thread, over its run of groups: how many rank above the threshold and
  // how many equal it; then the same counts over the runs before it, a
  // doubling scan's two buffers each.
  uint32_t above[kSelectThreads];
  uint32_t ties[kSelectThreads];
  uint32_t above_scan[2][kSelectThreads];
  uint32_t ties_scan[2][kSelectThreads];
  uint32_t prefix;
  uint32_t rest;
  // A pass's bucket and the count above it.
  uint32_t pick;
  uint32_t pick_above;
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
      // The first bucket from the top whose count with those above it reaches
      // `rest`: each bucket's count from the top by a doubling scan, then the
      // one bucket that reaches `rest` with the buckets above it short of it.
      par.run([&](uint32_t t) {
        if (t < 256) sh.from[0][t] = sh.hist[t];
      });
      uint32_t cur = 0;
      for (uint32_t d = 1; d < 256; d <<= 1) {
        par.run([&](uint32_t t) {
          if (t < 256) {
            sh.from[cur ^ 1][t] = sh.from[cur][t] + (t + d < 256 ? sh.from[cur][t + d] : 0u);
          }
        });
        cur ^= 1;
      }
      // The one bucket writes itself and the count above it; the prefix and
      // `rest` move after the barrier, every thread having read `rest`.
      par.run([&](uint32_t t) {
        if (t >= 256) return;
        const uint32_t through = sh.from[cur][t];
        const uint32_t above = through - sh.hist[t];
        if (through >= sh.rest && above < sh.rest) {
          sh.pick = t;
          sh.pick_above = above;
        }
      });
      par.run([&](uint32_t t) {
        if (t == 0) {
          sh.prefix = sh.prefix << 8 | sh.pick;
          sh.rest -= sh.pick_above;
        }
      });
    }
  }
  const bool all = sh.all != 0;
  const uint32_t threshold = sh.prefix;
  const uint32_t take_ties = all ? 0 : sh.rest;
  const uint32_t run = (n + T - 1) / T;
  // A dense row (`all`) takes every group in order and reads no score; the scores
  // stage may not have written them (`index_score_block`'s budget).
  par.run([&](uint32_t t) {
    const uint64_t lo = static_cast<uint64_t>(t) * run;
    uint32_t above = 0, ties = 0;
    for (uint64_t i = lo; i < lo + run && i < n; ++i) {
      const uint32_t k = all ? 0u : order_key(scores[i]);
      if (all || k > threshold) {
        ++above;
      } else if (k == threshold) {
        ++ties;
      }
    }
    sh.above[t] = above;
    sh.ties[t] = ties;
  });
  // The counts over the runs before each thread's: an inclusive doubling scan
  // over the threads, less the thread's own.
  par.run([&](uint32_t t) {
    sh.above_scan[0][t] = sh.above[t];
    sh.ties_scan[0][t] = sh.ties[t];
  });
  uint32_t cur = 0;
  for (uint32_t d = 1; d < T; d <<= 1) {
    par.run([&](uint32_t t) {
      sh.above_scan[cur ^ 1][t] = sh.above_scan[cur][t] + (t >= d ? sh.above_scan[cur][t - d] : 0u);
      sh.ties_scan[cur ^ 1][t] = sh.ties_scan[cur][t] + (t >= d ? sh.ties_scan[cur][t - d] : 0u);
    });
    cur ^= 1;
  }
  par.run([&](uint32_t t) {
    sh.above[t] = sh.above_scan[cur][t] - sh.above[t];
    sh.ties[t] = sh.ties_scan[cur][t] - sh.ties[t];
    if (t == T - 1) {
      sh.total = sh.above_scan[cur][t] + ds::min_u32(sh.ties_scan[cur][t], take_ties);
    }
  });
  int32_t* list = p.groups + static_cast<uint64_t>(row) * p.list_stride;
  par.run([&](uint32_t t) {
    uint32_t ties = sh.ties[t];
    uint32_t at = sh.above[t] + ds::min_u32(ties, take_ties);
    const uint64_t lo = static_cast<uint64_t>(t) * run;
    for (uint64_t i = lo; i < lo + run && i < n; ++i) {
      const uint32_t k = all ? 0u : order_key(scores[i]);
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

// Whether group `e` of a list of `count` keeps the list one the selection
// writes: strictly above the group before it (the first at least 0), and its
// first entry at most `t`.
DS_FN bool list_entry_ok(const int32_t* list, uint32_t e, uint32_t t, uint32_t group) {
  const int32_t gid = list[e];
  const int64_t prev = e == 0 ? -1 : list[e - 1];
  return gid > prev && static_cast<uint64_t>(gid) * group <= t;
}

// The keys a list of `count` groups whose entries are all `list_entry_ok`
// names for a query at entry `t`: every group but the last whole, the last up
// to `t`. A count of 0 or past `list_stride` names none.
DS_FN uint32_t list_keys(const int32_t* list, uint32_t count, uint32_t list_stride, uint32_t t,
                         uint32_t group) {
  if (count == 0 || count > list_stride) return 0;
  const uint64_t last = static_cast<uint64_t>(list[count - 1]);
  const uint64_t tail = static_cast<uint64_t>(t) + 1 - last * group;
  return (count - 1) * group + static_cast<uint32_t>(tail < group ? tail : group);
}

// The storage position of key `i` of `list`.
DS_FN uint32_t list_position(const int32_t* list, uint32_t i, uint32_t group, uint32_t key_off) {
  return static_cast<uint32_t>(list[i / group]) * group + i % group + key_off;
}

// The page of the list view holding storage position `pos` through the row's
// block `table`, or false where the table does not map it or the page is past
// 32 bits.
DS_FN bool list_page(const Qw4ListPagesParams& p, const int32_t* table, uint32_t pos,
                     uint32_t* page) {
  const uint32_t j = pos / p.block_size;
  if (j >= p.table_stride || table[j] < 0) return false;
  const uint64_t row0 = static_cast<uint64_t>(table[j]) * p.layers * 2u * p.block_size +
                        pos % p.block_size;
  const uint64_t id = row0 / p.page_size;
  if (id > 0xffffffffull) return false;
  *page = static_cast<uint32_t>(id);
  return true;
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
  const int32_t* table = p.tables + static_cast<uint64_t>(p.row_table[row]) * p.table_stride;
  const uint32_t threads = kBlockThreads;
  const uint32_t count = p.counts[row];
  const uint32_t entry = p.positions[row];
  par.run([&](uint32_t t) {
    if (t == 0) sh.bad = 0;
  });
  par.run([&](uint32_t t) {
    for (uint32_t e = t; e < count && e < p.list_stride; e += threads) {
      if (!list_entry_ok(list, e, entry, p.group)) sh.bad = 1u;
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0) {
      const uint32_t keys =
          sh.bad != 0 ? 0 : list_keys(list, count, p.list_stride, entry, p.group);
      const uint32_t pages = (keys + p.page_size - 1) / p.page_size;
      const bool fits = keys > 0 && p.indptr[row + 1] >= p.indptr[row] &&
                        p.indptr[row + 1] - p.indptr[row] == pages;
      sh.pages = fits ? pages : 0;
      sh.bad = fits ? 0u : 1u;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t k = t; k < sh.pages; k += threads) {
      uint32_t page = 0;
      if (!list_page(p, table, list_position(list, k * p.page_size, p.group, p.key_off), &page)) {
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
      uint32_t page = 0;
      list_page(p, table, list_position(list, k * p.page_size, p.group, p.key_off), &page);
      out[k] = page;
    }
  });
}

struct PagesAttnShared {
  float m;
  float denom;
  uint32_t keys;
  uint32_t bad;
};

// Pool row (from either base) of key `i` of a row whose pages start at `pages`.
DS_FN uint64_t pages_row(const Qw4AttendPagesParams& p, const uint32_t* pages, uint32_t i) {
  return static_cast<uint64_t>(pages[i / p.page_size]) * p.page_size + i % p.page_size;
}

// Block (row, query head): `qwk::attn_block` over the keys of the row's pages,
// in order.
template <class P>
DS_DEV void attend_pages_block(const Qw4AttendPagesParams& p, uint32_t row, uint32_t head,
                               const P& par, PagesAttnShared& sh) {
  const uint32_t g = head / (p.q_heads / p.kv_heads);
  const uint32_t width = p.kv_heads * p.head_dim;
  const uint64_t q_row = static_cast<uint64_t>(p.q_heads) * p.head_dim;
  const uint16_t* q = p.q + row * q_row + static_cast<uint64_t>(head) * p.head_dim;
  float* s = p.scores + (static_cast<uint64_t>(row) * p.q_heads + head) * p.list_cap;
  const uint32_t threads = kElementThreads;
  par.run([&](uint32_t t) {
    if (t == 0) {
      const uint32_t lo = p.indptr[row];
      const uint32_t hi = p.indptr[row + 1];
      const uint32_t last = p.last_page_len[row];
      const uint64_t keys = hi > lo && last >= 1 && last <= p.page_size
                                ? static_cast<uint64_t>(hi - lo - 1) * p.page_size + last
                                : 0;
      sh.keys = keys <= p.list_cap ? static_cast<uint32_t>(keys) : 0;
      sh.bad = sh.keys == 0 ? 1u : 0u;
    }
  });
  const uint32_t* pages = p.indices + p.indptr[row];
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < sh.keys; i += threads) {
      if (pages_row(p, pages, i) >= p.pool_rows) sh.bad = 1u;
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0 && sh.bad != 0) {
      sh.keys = 0;
      ds::status_or(p.status, QW4_STATUS_BAD_INDEX);
    }
  });
  const uint32_t& visible = sh.keys;
  const uint64_t kv_off = static_cast<uint64_t>(g) * p.head_dim;
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < visible; i += threads) {
      const uint16_t* k = p.k_base + pages_row(p, pages, i) * width + kv_off;
      s[i] = qwk::pinned_dot_bf16(q, k, p.head_dim) * p.scale;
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
      o = o + s[i] * ds::bf16_value((p.v_base + pages_row(p, pages, i) * width + kv_off)[t]);
    }
    p.o[row * q_row + static_cast<uint64_t>(head) * p.head_dim + t] =
        ds::bf16_store(ds::bf16_round(o));
  });
}

}  // namespace q4k
