// The Qwen4 fast profile's sampler: one source for the device and for the host
// check (`eidola-engine-cuda`'s `oracle/qwen4_launch_host.cc`), bit-identical
// to `eidola-engine-cuda`'s `qwen4::sampler`, whose definition it computes:
//
// - a greedy row's token is the lowest-id argmax of its logits;
// - otherwise ids rank by (logit descending, id ascending), with -0 and +0
//   one value; `e_i = fexp((l_i − l_top) · (1 / t))` in f32 (`fexp` below,
//   `e_top = 1`);
// - top-k keeps the first `top_k` ranks; top-p the shortest rank prefix of
//   those whose mass reaches `top_p` times theirs; min-p the kept ids with
//   `e_i ≥ min_p`;
// - the token is the smallest kept id whose mass prefix in id order passes
//   `u · M(kept)` (`u` the row's seeded uniform), or failing that the largest
//   kept id with `e > 0`.
//
// The mass `M(S)` of a set of ids is one fixed f32 tree: each chunk of 256
// ids' members summed in id order from +0, each group of 32 chunks' sums in
// order from +0, the groups' sums in order from +0; a prefix through id `i`
// is `(groups before) + ((chunks before, in its group) + (its chunk through
// i))`, which is `M` of the set's ids up to `i`.
//
// A block computes one row (`sample_block`). A row asking for top-k up to
// `kCap` ranks its candidates: the keys of its logits' order are counted in
// histograms twelve, twelve and eight bits at a time until the keys at or
// above the bucket reaching `top_k` are at most `kCap` (or, at one value of
// the logits, by the lowest ids of that value), gathered, and ranked by
// counting; every sum after that is over them. A row without such a top-k
// sums its chunks with a thread a chunk, finds a top-k past `kCap`, top-p's
// prefix and the draw by searching thresholds of (key, id), each tested by
// one such pass. Counts are integers and the candidates are ranked by their
// keys and ids, so neither the order of the histogram's atomics nor that of
// the gather's enters a result.
//
// Arithmetic is IEEE f32 `+ - * /` in the order written, built without
// contraction (`--fmad=false`, the host at `-ffp-contract=off`).
#pragma once

#include "qwen4_sample_abi.cuh"
#include "qwen_ops.cuh"

namespace q4s {

constexpr uint32_t kThreads = 512;
// Ids a chunk, chunks a group, and the most of each a row has.
constexpr uint32_t kChunk = 256;
constexpr uint32_t kGroup = 32;
constexpr uint32_t kMaxChunks = QW4_SAMPLE_MAX_VOCAB / kChunk;
constexpr uint32_t kMaxGroups = kMaxChunks / kGroup;
// The most candidates a row ranks, and the largest top-k it ranks them for.
constexpr uint32_t kCap = 1024;
// Histogram bins (the first level's).
constexpr uint32_t kBins = 4096;
constexpr uint32_t kNone = 0xffffffffu;
// Values a thread loads before it uses them.
constexpr uint32_t kAhead = 8;
// Threads of a decide block, a sequence each.
constexpr uint32_t kDecideThreads = 128;

static_assert(kMaxChunks == 1024 && kMaxGroups == 32, "the tree's shape");

// ---- the exponential ----
//
// `e^x` for `x ≤ 0` in f32 `+ - *` alone: 0 below −86 (and for −inf);
// otherwise `n = rint(x · log2 e)`, `r = (x − n · ln2_hi) − n · ln2_lo`
// (`ln2_hi` has 15 significant bits, so `n · ln2_hi` is exact for `|n| ≤
// 124`), `p` the degree-7 Taylor polynomial of `e^r` by Horner, `p · 2ⁿ`
// (exact: a normal result). `fexp(0) = 1`; within a few ulp of `e^x`
// elsewhere (`qwen4::sampler`'s tests bound it).
constexpr float kExpFloor = -86.0f;
constexpr float kLog2e = 0x1.715476p+0f;
constexpr float kLn2Hi = 0x1.62e4p-1f;
constexpr float kLn2Lo = 0x1.7f7d1cp-20f;
// `1 / k!` for `k = 2 ..= 7`, rounded to f32.
constexpr float kExpC2 = 0x1p-1f;
constexpr float kExpC3 = 0x1.555556p-3f;
constexpr float kExpC4 = 0x1.555556p-5f;
constexpr float kExpC5 = 0x1.111112p-7f;
constexpr float kExpC6 = 0x1.6c16c2p-10f;
constexpr float kExpC7 = 0x1.a01a02p-13f;

DS_FN float rint_even(float x) {
#if defined(__CUDA_ARCH__)
  return rintf(x);
#else
  return std::nearbyint(x);
#endif
}

DS_FN float fexp(float x) {
  if (!(x >= kExpFloor)) return 0.0f;
  const float n = rint_even(x * kLog2e);
  const float r = (x - n * kLn2Hi) - n * kLn2Lo;
  float p = kExpC7;
  p = p * r + kExpC6;
  p = p * r + kExpC5;
  p = p * r + kExpC4;
  p = p * r + kExpC3;
  p = p * r + kExpC2;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t ni = static_cast<int32_t>(n);
  return p * ds::f32_from_bits(static_cast<uint32_t>(ni + 127) << 23);
}

// ---- keys and masses ----

// The logits' order as an unsigned integer, -0 as +0.
DS_FN uint32_t logit_key(float l) {
  const uint32_t b = ds::f32_bits(l == 0.0f ? 0.0f : l);
  return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

// Whether (key a, id a) ranks before (key b, id b).
DS_FN bool ranks_before(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) {
  return ka > kb || (ka == kb && ia < ib);
}

// The mass of ids added in ascending order (absent ids add nothing, which the
// tree's +0 terms do not change): `prefix()` after each, `prefix()` after the
// last the mass.
struct Mass {
  float total;
  float group;
  float chunk;
  uint32_t c;
  DS_FN void start() {
    total = 0.0f;
    group = 0.0f;
    chunk = 0.0f;
    c = kNone;
  }
  DS_FN void add(uint32_t id, float v) {
    const uint32_t ci = id / kChunk;
    if (ci != c) {
      if (c != kNone) {
        group = group + chunk;
        if (ci / kGroup != c / kGroup) {
          total = total + group;
          group = 0.0f;
        }
      }
      chunk = 0.0f;
      c = ci;
    }
    chunk = chunk + v;
  }
  DS_FN float prefix() const { return total + (group + chunk); }
};

// SplitMix64's finalizer (`sampling::mix64`).
DS_FN uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// The seeded uniform (`sampling::uniform`, stream `Sample`): 24 bits, exact
// in f32.
DS_FN float uniform(uint64_t seed, uint32_t position) {
  const uint64_t w = mix64(mix64(seed) ^ mix64(static_cast<uint64_t>(position) *
                                               0x9e3779b97f4a7c15ull));
  return static_cast<float>(static_cast<uint32_t>(w >> 40)) * 0x1p-24f;
}

// ---- device-only helpers with host equivalents ----

#if defined(__CUDACC__)
DS_DEV uint32_t fetch_add(uint32_t* at, uint32_t v) { return atomicAdd(at, v); }
#else
inline uint32_t fetch_add(uint32_t* at, uint32_t v) {
  const uint32_t old = *at;
  *at = old + v;
  return old;
}
#endif

// One count into `hist[bin]` (none for `kNone`). Every lane of a warp calls
// it together on the device, which adds each bin's lanes in one atomic.
DS_FN void hist_add(uint32_t* hist, uint32_t bin) {
#if defined(__CUDA_ARCH__)
  const uint32_t peers = __match_any_sync(0xffffffffu, bin);
  if (bin != kNone && (threadIdx.x % 32) == static_cast<uint32_t>(__ffs(peers) - 1)) {
    atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
  }
#else
  if (bin != kNone) hist[bin] += 1;
#endif
}

// ---- the block ----

struct SampleShared {
  union {
    uint32_t hist[kBins];
    float csum[kMaxChunks];
  } u;
  uint32_t scan[2][kThreads];
  uint32_t own[kThreads];
  // Per thread its argmax, then the gathered candidates.
  uint32_t cand_key[kCap];
  uint32_t cand_id[kCap];
  // The candidates' ids in rank order, their `e`, and their ranks in id order.
  uint32_t id[kCap];
  float e[kCap];
  uint32_t by_id[kCap];
  float gsum[kMaxGroups];
  uint32_t top;
  uint32_t bad;
  uint32_t count;
  uint32_t prefix;
  uint32_t above;
  uint32_t pick;
  uint32_t pick_above;
  uint32_t pick_ge;
  uint32_t stop;
  uint32_t found;
  uint32_t token;
  float result;
};
static_assert(sizeof(SampleShared) <= 48 * 1024, "static shared memory");

// The bucket of `hist[0 .. bins)` reaching `need` from the top: `pick` the
// largest bin `b` with `sum(hist[b ..]) ≥ need`, `pick_ge` that sum and
// `pick_above` `sum(hist[b + 1 ..])`. Requires `sum(hist) ≥ need ≥ 1`.
template <class P>
DS_DEV void select_bin(const P& par, SampleShared& sh, uint32_t bins, uint32_t need) {
  const uint32_t per = bins >= kThreads ? bins / kThreads : 1u;
  const auto own = [&](uint32_t t) {
    uint32_t s = 0;
    for (uint32_t j = 0; j < per; ++j) {
      const uint32_t b = t * per + j;
      if (b < bins) s += sh.u.hist[b];
    }
    return s;
  };
  par.run([&](uint32_t t) { sh.scan[0][t] = own(t); });
  uint32_t cur = 0;
  for (uint32_t d = 1; d < kThreads; d <<= 1) {
    par.run([&](uint32_t t) {
      sh.scan[cur ^ 1][t] = sh.scan[cur][t] + (t + d < kThreads ? sh.scan[cur][t + d] : 0u);
    });
    cur ^= 1;
  }
  par.run([&](uint32_t t) {
    // Keys in the bins after this thread's.
    uint32_t run = sh.scan[cur][t] - own(t);
    for (uint32_t j = per; j-- > 0;) {
      const uint32_t b = t * per + j;
      if (b >= bins) continue;
      const uint32_t ge = run + sh.u.hist[b];
      if (ge >= need && run < need) {
        sh.pick = b;
        sh.pick_above = run;
        sh.pick_ge = ge;
      }
      run = ge;
    }
  });
}

// The threshold of the first `k` ranks (`1 ≤ k < n`): `sh.prefix` the key of
// rank `k − 1` and `sh.above` the count of keys above it; or, with `cap`,
// stopping early at a bucket whose keys at or above its lowest are at most
// `kCap`: `sh.stop` set, `sh.prefix` that lowest key. Expects the first
// level's histogram in `sh.u.hist`.
template <class P>
DS_DEV void rank_threshold(const P& par, SampleShared& sh, const float* l, uint32_t n,
                           uint32_t k, bool cap) {
  par.run([&](uint32_t t) {
    if (t == 0) {
      sh.prefix = 0;
      sh.above = 0;
      sh.stop = 0;
    }
  });
  for (uint32_t level = 0; level < 3; ++level) {
    const uint32_t width = level < 2 ? 12u : 8u;
    const uint32_t shift = level == 0 ? 20u : level == 1 ? 8u : 0u;
    const uint32_t bins = 1u << width;
    if (level > 0) {
      const uint32_t prefix = sh.prefix;
      par.run([&](uint32_t t) {
        for (uint32_t b = t; b < bins; b += kThreads) sh.u.hist[b] = 0;
      });
      par.run([&](uint32_t t) {
        for (uint32_t base = 0; base < n; base += kAhead * kThreads) {
          float v[kAhead];
          QW_UNROLL
          for (uint32_t j = 0; j < kAhead; ++j) {
            const uint32_t i = base + t + j * kThreads;
            v[j] = i < n ? l[i] : 0.0f;
          }
          QW_UNROLL
          for (uint32_t j = 0; j < kAhead; ++j) {
            const uint32_t i = base + t + j * kThreads;
            const uint32_t key = logit_key(v[j]);
            const bool in = i < n && (key >> (shift + width)) == prefix;
            hist_add(sh.u.hist, in ? (key >> shift) & (bins - 1u) : kNone);
          }
        }
      });
    }
    select_bin(par, sh, bins, k - sh.above);
    par.run([&](uint32_t t) {
      if (t != 0) return;
      sh.prefix = (sh.prefix << width) | sh.pick;
      if (cap && sh.above + sh.pick_ge <= kCap) {
        sh.prefix <<= shift;
        sh.stop = 1;
      } else {
        sh.above += sh.pick_above;
      }
    });
    if (sh.stop != 0) return;
  }
}

// Over contiguous runs of ids a thread, the ids whose key is `tie`, in id
// order: the first `take` of them gathered as candidates from `sh.count` on
// (with `gather`), and `sh.found` the id of the `take`-th.
template <class P>
DS_DEV void take_ties(const P& par, SampleShared& sh, const float* l, uint32_t n, uint32_t tie,
                      uint32_t take, bool gather) {
  const uint32_t run = (n + kThreads - 1) / kThreads;
  par.run([&](uint32_t t) {
    uint32_t c = 0;
    for (uint32_t i = t * run; i < (t + 1) * run && i < n; ++i) c += logit_key(l[i]) == tie;
    sh.scan[0][t] = c;
    sh.own[t] = c;
  });
  uint32_t cur = 0;
  for (uint32_t d = 1; d < kThreads; d <<= 1) {
    par.run([&](uint32_t t) {
      sh.scan[cur ^ 1][t] = sh.scan[cur][t] + (t >= d ? sh.scan[cur][t - d] : 0u);
    });
    cur ^= 1;
  }
  const uint32_t base = sh.count;
  par.run([&](uint32_t t) {
    uint32_t g = sh.scan[cur][t] - sh.own[t];
    for (uint32_t i = t * run; i < (t + 1) * run && i < n && g < take; ++i) {
      if (logit_key(l[i]) != tie) continue;
      if (gather) {
        sh.cand_key[base + g] = tie;
        sh.cand_id[base + g] = i;
      }
      if (g + 1 == take) sh.found = i;
      ++g;
    }
  });
}

// `e` of logit `x` against the top's.
DS_FN float e_of(float x, float lt, float inv_t) { return fexp((x - lt) * inv_t); }

// The row's candidate path: the first `k` ranks (`1 ≤ k ≤ kCap`, `k < n`)
// ranked into `sh.key`, `sh.id`, `sh.e`, `sh.by_id`; the token into
// `sh.token`.
template <class P>
DS_DEV void candidate_row(const P& par, SampleShared& sh, const Qw4SampleRow& row,
                          const float* l, uint32_t n, float lt, float inv_t) {
  const uint32_t k = row.top_k;
  rank_threshold(par, sh, l, n, k, true);
  const bool stopped = sh.stop != 0;
  const uint32_t floor = stopped ? sh.prefix : sh.prefix + 1u;
  // Every key at or above `floor`.
  par.run([&](uint32_t t) {
    if (t == 0) sh.count = 0;
  });
  par.run([&](uint32_t t) {
    for (uint32_t base = 0; base < n; base += kAhead * kThreads) {
      float v[kAhead];
      QW_UNROLL
      for (uint32_t j = 0; j < kAhead; ++j) {
        const uint32_t i = base + t + j * kThreads;
        v[j] = i < n ? l[i] : 0.0f;
      }
      QW_UNROLL
      for (uint32_t j = 0; j < kAhead; ++j) {
        const uint32_t i = base + t + j * kThreads;
        const uint32_t key = logit_key(v[j]);
        if (i < n && key >= floor) {
          const uint32_t at = fetch_add(&sh.count, 1u);
          if (at < kCap) {
            sh.cand_key[at] = key;
            sh.cand_id[at] = i;
          }
        }
      }
    }
  });
  if (!stopped) {
    // One value of the logits holds the boundary: its lowest ids, after the
    // keys above it.
    take_ties(par, sh, l, n, sh.prefix, k - sh.count, true);
    par.run([&](uint32_t t) {
      if (t == 0) sh.count = k;
    });
  }
  const uint32_t count = sh.count < kCap ? sh.count : kCap;
  // Rank order by counting: each candidate's rank is how many rank before it.
  par.run([&](uint32_t t) {
    for (uint32_t c = t; c < count; c += kThreads) {
      const uint32_t kc = sh.cand_key[c], ic = sh.cand_id[c];
      uint32_t r = 0;
      for (uint32_t j = 0; j < count; ++j) r += ranks_before(sh.cand_key[j], sh.cand_id[j], kc, ic);
      sh.id[r] = ic;
    }
  });
  par.run([&](uint32_t t) {
    for (uint32_t r = t; r < k; r += kThreads) sh.e[r] = e_of(l[sh.id[r]], lt, inv_t);
  });
  par.run([&](uint32_t t) {
    for (uint32_t r = t; r < k; r += kThreads) {
      uint32_t pos = 0;
      for (uint32_t j = 0; j < k; ++j) pos += sh.id[j] < sh.id[r];
      sh.by_id[pos] = r;
    }
  });
  par.run([&](uint32_t t) {
    if (t != 0) return;
    // The mass of the first `m` ranks.
    const auto mass = [&](uint32_t m) {
      Mass a;
      a.start();
      for (uint32_t j = 0; j < k; ++j) {
        const uint32_t r = sh.by_id[j];
        if (r < m) a.add(sh.id[r], sh.e[r]);
      }
      return a.prefix();
    };
    uint32_t keep = k;
    if (row.top_p < 1.0f) {
      const float target = row.top_p * mass(k);
      uint32_t lo = 1, hi = k;
      while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (mass(mid) >= target) hi = mid; else lo = mid + 1;
      }
      keep = lo;
    }
    const auto kept = [&](uint32_t r) { return r < keep && sh.e[r] >= row.min_p; };
    Mass a;
    a.start();
    for (uint32_t j = 0; j < k; ++j) {
      const uint32_t r = sh.by_id[j];
      if (kept(r)) a.add(sh.id[r], sh.e[r]);
    }
    const float target = uniform(row.seed, row.position) * a.prefix();
    uint32_t token = kNone;
    a.start();
    for (uint32_t j = 0; j < k; ++j) {
      const uint32_t r = sh.by_id[j];
      if (!kept(r)) continue;
      a.add(sh.id[r], sh.e[r]);
      if (sh.e[r] > 0.0f && a.prefix() > target) {
        token = sh.id[r];
        break;
      }
    }
    if (token == kNone) {
      // No prefix passed: the largest kept id with `e > 0`.
      for (uint32_t j = 0; j < k; ++j) {
        const uint32_t r = sh.by_id[j];
        if (kept(r) && sh.e[r] > 0.0f) token = sh.id[r];
      }
    }
    sh.token = token;
  });
}

// A rank threshold: id `i` with key `key` is in it when `key > kt`, or `key ==
// kt` and `i ≤ it`.
struct Cut {
  uint32_t kt;
  uint32_t it;
  DS_FN bool has(uint32_t key, uint32_t i) const { return key > kt || (key == kt && i <= it); }
};

// The row's threshold path, the vocabulary a thread a chunk.
template <class P>
DS_DEV void vocabulary_row(const P& par, SampleShared& sh, const Qw4SampleRow& row,
                           const float* l, uint32_t n, float lt, float inv_t) {
  const uint32_t chunks = (n + kChunk - 1) / kChunk;
  const uint32_t groups = (chunks + kGroup - 1) / kGroup;
  // Every id: the lowest key of all is that of -inf, above 0.
  Cut k0{0u, n - 1};
  if (row.top_k > 0 && row.top_k < n) {
    rank_threshold(par, sh, l, n, row.top_k, false);
    const uint32_t kt = sh.prefix;
    par.run([&](uint32_t t) {
      if (t == 0) sh.count = 0;
    });
    take_ties(par, sh, l, n, kt, row.top_k - sh.above, false);
    k0 = Cut{kt, sh.found};
  }
  // The mass of the ids `in(key, i, e)` keeps, leaving its chunk and group sums.
  const auto mass = [&](auto in) {
    par.run([&](uint32_t t) {
      for (uint32_t c = t; c < chunks; c += kThreads) {
        float s = 0.0f;
        for (uint32_t i = c * kChunk; i < (c + 1) * kChunk && i < n; ++i) {
          const float x = l[i];
          const float e = e_of(x, lt, inv_t);
          if (in(logit_key(x), i, e)) s = s + e;
        }
        sh.u.csum[c] = s;
      }
    });
    par.run([&](uint32_t t) {
      for (uint32_t g = t; g < groups; g += kThreads) {
        float s = 0.0f;
        for (uint32_t c = g * kGroup; c < (g + 1) * kGroup && c < chunks; ++c) s = s + sh.u.csum[c];
        sh.gsum[g] = s;
      }
    });
    par.run([&](uint32_t t) {
      if (t != 0) return;
      float s = 0.0f;
      for (uint32_t g = 0; g < groups; ++g) s = s + sh.gsum[g];
      sh.result = s;
    });
    return sh.result;
  };
  Cut kp = k0;
  if (row.top_p < 1.0f) {
    const float target = row.top_p * mass([&](uint32_t key, uint32_t i, float) {
      return k0.has(key, i);
    });
    // The largest key whose keys at or above it reach the target, the lowest
    // such key a member holds, then the fewest ids of that key.
    uint32_t v = 0;
    for (uint32_t b = 32; b-- > 0;) {
      const uint32_t c = v | (1u << b);
      const float m = mass([&](uint32_t key, uint32_t i, float) { return k0.has(key, i) && key >= c; });
      if (m >= target) v = c;
    }
    par.run([&](uint32_t t) {
      uint32_t lo = kNone;
      for (uint32_t i = t; i < n; i += kThreads) {
        const uint32_t key = logit_key(l[i]);
        if (k0.has(key, i) && key >= v && key < lo) lo = key;
      }
      sh.scan[0][t] = lo;
    });
    for (uint32_t w = kThreads / 2; w > 0; w >>= 1) {
      par.run([&](uint32_t t) {
        if (t < w && sh.scan[0][t + w] < sh.scan[0][t]) sh.scan[0][t] = sh.scan[0][t + w];
      });
    }
    const uint32_t pt = sh.scan[0][0];
    uint32_t lo = 0, hi = n - 1;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      const Cut c{pt, mid};
      const float m = mass([&](uint32_t key, uint32_t i, float) { return k0.has(key, i) && c.has(key, i); });
      if (m >= target) hi = mid; else lo = mid + 1;
    }
    kp = Cut{pt, lo};
  }
  const float min_p = row.min_p;
  const auto kept = [&](uint32_t key, uint32_t i, float e) {
    return k0.has(key, i) && kp.has(key, i) && e >= min_p;
  };
  const float total = mass(kept);
  // The draw: the group, the chunk, then the id whose prefix passes the target.
  par.run([&](uint32_t t) {
    if (t != 0) return;
    const float target = uniform(row.seed, row.position) * total;
    uint32_t token = kNone;
    float before = 0.0f;
    for (uint32_t g = 0; g < groups && token == kNone; ++g) {
      if (before + sh.gsum[g] > target) {
        float cbase = 0.0f;
        for (uint32_t c = g * kGroup; c < (g + 1) * kGroup && c < chunks && token == kNone; ++c) {
          if (before + (cbase + sh.u.csum[c]) > target) {
            float cum = 0.0f;
            for (uint32_t i = c * kChunk; i < (c + 1) * kChunk && i < n; ++i) {
              const float x = l[i];
              const float e = e_of(x, lt, inv_t);
              if (!kept(logit_key(x), i, e)) continue;
              cum = cum + e;
              if (e > 0.0f && before + (cbase + cum) > target) {
                token = i;
                break;
              }
            }
          }
          cbase = cbase + sh.u.csum[c];
        }
      }
      before = before + sh.gsum[g];
    }
    sh.token = token;
  });
  if (sh.token != kNone) return;
  // No prefix passed: the largest kept id with `e > 0`.
  par.run([&](uint32_t t) {
    uint32_t last = kNone;
    for (uint32_t i = t; i < n; i += kThreads) {
      const float x = l[i];
      const float e = e_of(x, lt, inv_t);
      if (kept(logit_key(x), i, e) && e > 0.0f) last = i;
    }
    sh.scan[0][t] = last;
  });
  for (uint32_t w = kThreads / 2; w > 0; w >>= 1) {
    par.run([&](uint32_t t) {
      if (t >= w) return;
      const uint32_t a = sh.scan[0][t], b = sh.scan[0][t + w];
      if (b != kNone && (a == kNone || b > a)) sh.scan[0][t] = b;
    });
  }
  par.run([&](uint32_t t) {
    if (t == 0) sh.token = sh.scan[0][0];
  });
}

// Block `block`: its row's token.
template <class P>
DS_DEV void sample_block(const Qw4SampleParams& p, uint32_t block, const P& par,
                         SampleShared& sh) {
  const uint32_t set = block < p.num_rows[0] ? 0u : 1u;
  const uint32_t r = set == 0 ? block : block - p.num_rows[0];
  if (set == 1 && r >= p.num_rows[1]) return;
  const Qw4SampleRow row = p.rows[set][r];
  const uint32_t n = p.n;
  const float* l = p.logits + static_cast<uint64_t>(row.logit_row) * p.logits_stride;
  const bool greedy = !(row.temperature > 0.0f);
  // Whether the row has a top-k to find, and whether it ranks its candidates.
  const bool ranked = !greedy && row.top_k > 0 && row.top_k < n;
  const bool cand = ranked && row.top_k <= kCap;
  par.run([&](uint32_t t) {
    if (ranked) {
      for (uint32_t b = t; b < kBins; b += kThreads) sh.u.hist[b] = 0;
    }
  });
  // Each thread's lowest-id argmax and non-finite check over its ids, and a
  // ranked row's first histogram.
  par.run([&](uint32_t t) {
    uint32_t best = 0, at = kNone, bad = 0;
    for (uint32_t base = 0; base < n; base += kAhead * kThreads) {
      float v[kAhead];
      QW_UNROLL
      for (uint32_t j = 0; j < kAhead; ++j) {
        const uint32_t i = base + t + j * kThreads;
        v[j] = i < n ? l[i] : 0.0f;
      }
      QW_UNROLL
      for (uint32_t j = 0; j < kAhead; ++j) {
        const uint32_t i = base + t + j * kThreads;
        const uint32_t key = logit_key(v[j]);
        if (i < n) {
          if (ds::is_nan(v[j]) || v[j] == INFINITY) bad = 1;
          if (at == kNone || key > best) {
            best = key;
            at = i;
          }
        }
        if (ranked) hist_add(sh.u.hist, i < n ? key >> 20 : kNone);
      }
    }
    sh.cand_key[t] = best;
    sh.cand_id[t] = at;
    sh.scan[0][t] = bad;
  });
  for (uint32_t w = kThreads / 2; w > 0; w >>= 1) {
    par.run([&](uint32_t t) {
      if (t >= w) return;
      const uint32_t ka = sh.cand_key[t], ia = sh.cand_id[t];
      const uint32_t kb = sh.cand_key[t + w], ib = sh.cand_id[t + w];
      if (ib != kNone && (ia == kNone || ranks_before(kb, ib, ka, ia))) {
        sh.cand_key[t] = kb;
        sh.cand_id[t] = ib;
      }
      sh.scan[0][t] |= sh.scan[0][t + w];
    });
  }
  par.run([&](uint32_t t) {
    if (t == 0) {
      sh.top = sh.cand_id[0];
      sh.bad = sh.scan[0][0];
    }
  });
  const uint32_t top = sh.top;
  uint32_t* out = p.tokens[set] + r;
  const float lt = l[top];
  if (sh.bad != 0 || (!greedy && lt == -INFINITY)) {
    par.run([&](uint32_t t) {
      if (t == 0) {
        ds::status_or(p.status, QW4_SAMPLE_NON_FINITE);
        *out = 0;
      }
    });
    return;
  }
  if (greedy) {
    par.run([&](uint32_t t) {
      if (t == 0) *out = top;
    });
    return;
  }
  const float inv_t = 1.0f / row.temperature;
  if (cand) {
    candidate_row(par, sh, row, l, n, lt, inv_t);
  } else {
    vocabulary_row(par, sh, row, l, n, lt, inv_t);
  }
  par.run([&](uint32_t t) {
    if (t == 0) *out = sh.token < n ? sh.token : 0u;
  });
}

// Sequence `r`'s accepted drafts and its sample after them.
DS_FN void decide_thread(const Qw4SampleDecideParams& p, uint32_t r) {
  if (r >= p.rows) return;
  const uint32_t k = p.num_drafts[r];
  for (uint32_t i = 0; i < k; ++i) {
    if (p.drafts[static_cast<uint64_t>(p.draft_row[r]) + static_cast<uint64_t>(i) * p.draft_step] >=
        p.n) {
      ds::status_or(p.status, QW4_SAMPLE_BAD_TOKEN);
      p.counts[r] = 0;
      return;
    }
  }
  for (uint32_t i = 0; i <= k; ++i) {
    const uint32_t token = p.tokens[p.target_row[r] + i];
    p.out[static_cast<uint64_t>(r) * p.stride + i] = token;
    if (i == k ||
        p.drafts[static_cast<uint64_t>(p.draft_row[r]) + static_cast<uint64_t>(i) * p.draft_step] !=
            token) {
      p.counts[r] = i + 1;
      return;
    }
  }
}

}  // namespace q4s
