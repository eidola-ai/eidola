// The Qwen4 kernels' bodies (`eidola-engine-kernels`' `csrc/qwen4_*.cuh`, the
// C++ a GPU compiles) as a host library: one function per entry, each
// repeating its kernel's entry over the grid the Rust wrapper computed. Blocks
// and threads run in descending order and shared memory starts as garbage, so
// a body that reads what another thread writes inside a phase, or reads shared
// memory it never wrote, shows up. Dev-only: built by the crate's tests with
// the system C++ compiler at `-ffp-contract=off`; never part of the engine.

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "qwen4_dn.cuh"
#include "qwen4_dn_rec.cuh"
#include "qwen4_gdn_chunk.cuh"
#include "qwen4_index.cuh"
#include "qwen4_moe.cuh"
#include "qwen4_ops.cuh"
#include "qwen4_sample.cuh"

namespace {

constexpr uint8_t kGarbage = 0xa5;

template <class S>
void garbage(S* s) {
  std::memset(static_cast<void*>(s), kGarbage, sizeof(S));
}

const ds::Par kParUnit{q4k::kUnitThreads, true};
constexpr uint32_t kWarps = q4k::kBlockThreads / q4k::kWarp;

template <class F>
void element_grid(uint32_t gx, uint32_t gy, uint32_t threads, F f) {
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;)
      for (uint32_t t = threads; t-- > 0;) f(x, y, t);
}

// `eidola_qwen4_dn_rec`'s entry (`eidola_qwen4_dn_rec_reversed`'s with
// `kReversed`): every thread's share of its column kept across the tokens,
// the block's staged chunks between barriers, a column's four threads
// exchanging their partial sums as the device's shuffles do, and a position's
// output taken with the next position's `r` (`dn_fma_out_decay`), the last
// one's after the loop.
template <bool kReversed>
void host_dn_rec_fast(const QwDnRecParams* p, uint32_t gx, uint32_t gy) {
  constexpr uint32_t kT = qwk::kDnThreads;
  constexpr uint32_t kG = qwk::kDnGroup;
  qwk::DnRecShared sh;
  std::unique_ptr<float[]> st(new float[static_cast<size_t>(kT) * qwk::kDnPer]);
  std::unique_ptr<qwk::DnFetch[]> f(new qwk::DnFetch[kT]);
  float part[kT];
  float out[kT];
  float x[qwk::kDnPer];
  // Steps 2 and 1 of every column's tree, then the +0 tail.
  auto group_sum = [&](float (&v)[kT]) {
    for (uint32_t w = 2; w > 0; w >>= 1) {
      float next[kT];
      for (uint32_t t = kT; t-- > 0;) next[t] = qwk::dn_tree_step(v[t], v[t ^ w], t % kG, w);
      std::memcpy(v, next, sizeof next);
    }
    for (uint32_t t = kT; t-- > 0;) v[t] = v[t] + 0.0f;
  };
  const uint32_t slices = qwk::dn_rec_slices(p->v_dim);
  for (uint32_t h = gy; h-- > 0;)
    for (uint32_t bx = gx; bx-- > 0;) {
      garbage(&sh);
      const uint32_t slice = bx % slices;
      const QwDnSeq s = p->seqs[bx / slices];
      auto col = [&](uint32_t t) { return slice * qwk::kDnCols + t / kG; };
      for (uint32_t t = kT; t-- > 0;) {
        qwk::dn_rec_fetch(*p, s, h, slice, 0, t, f[t]);
        qwk::dn_rec_load(*p, s, h, col(t), t % kG, &st[t * qwk::kDnPer]);
        qwk::dn_rec_stores(*p, s, 0, h, col(t), t % kG, &st[t * qwk::kDnPer]);
      }
      for (uint32_t t = kT; t-- > 0;) qwk::dn_rec_put(f[t], t, sh, 0);
      // The position whose output is due, and where its query is staged.
      bool due = false;
      uint32_t due_b = 0, due_u = 0, due_at = 0;
      auto emit = [&](const float (&o)[kT]) {
        for (uint32_t t = kT; t-- > 0;)
          if (t % kG == 0 && col(t) < p->v_dim) qwk::dn_rec_out(*p, s.first + due_at, h, col(t), o[t]);
      };
      uint32_t b = 0;
      for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk, b ^= 1) {
        const bool more = base + qwk::kDnChunk < s.count;
        if (more)
          for (uint32_t t = kT; t-- > 0;)
            qwk::dn_rec_fetch(*p, s, h, slice, base + qwk::kDnChunk, t, f[t]);
        const uint32_t n = s.count - base < qwk::kDnChunk ? s.count - base : qwk::kDnChunk;
        for (uint32_t u = 0; u < n; ++u) {
          const uint32_t i = base + u;
          if (due) {
            for (uint32_t t = kT; t-- > 0;)
              q4k::dn_fma_out_decay<kReversed>(&st[t * qwk::kDnPer], sh.q[due_b][due_u][t % kG],
                                               sh.k[b][u][t % kG], sh.alpha[b][u], out[t],
                                               part[t]);
            group_sum(out);
            group_sum(part);
            emit(out);
          } else {
            for (uint32_t t = kT; t-- > 0;) {
              qwk::dn_row(sh.k[b][u][t % kG], x);
              part[t] = q4k::dn_fma_decay<kReversed>(&st[t * qwk::kDnPer], x, sh.alpha[b][u]);
            }
            group_sum(part);
          }
          for (uint32_t t = kT; t-- > 0;) {
            qwk::dn_row(sh.k[b][u][t % kG], x);
            q4k::dn_fma_update(&st[t * qwk::kDnPer], x, sh.v[b][u][t / kG], sh.beta[b][u],
                               part[t]);
          }
          due = i >= s.out_from;
          due_b = b;
          due_u = u;
          due_at = i;
          for (uint32_t t = kT; t-- > 0;)
            qwk::dn_rec_stores(*p, s, i + 1, h, col(t), t % kG, &st[t * qwk::kDnPer]);
        }
        if (more) {
          garbage(&sh.k[b ^ 1]);
          garbage(&sh.q[b ^ 1]);
          garbage(&sh.v[b ^ 1]);
          garbage(&sh.alpha[b ^ 1]);
          garbage(&sh.beta[b ^ 1]);
          for (uint32_t t = kT; t-- > 0;) qwk::dn_rec_put(f[t], t, sh, b ^ 1);
        }
      }
      if (due) {
        for (uint32_t t = kT; t-- > 0;) {
          qwk::dn_row(sh.q[due_b][due_u][t % kG], x);
          out[t] = q4k::dn_fma_partial<kReversed>(&st[t * qwk::kDnPer], x);
        }
        group_sum(out);
        emit(out);
      }
    }
}

// The chunked forward's phase runner: every thread index of a phase,
// descending.
struct GdnPar {
  template <class F>
  void run(F&& f) const {
    for (uint32_t t = gdnc::kThreads; t-- > 0;) f(t);
  }
};

// The chunked forward's tensor-core device on the host: tensor memory as 128
// lanes of 512 f32 columns, NaN until written; thread `t` reaches lane
// `32 ((t / 32) mod 4) + t mod 32`. An MMA runs once, for thread 0: each
// accumulator element takes its K steps of 16 in ascending order, each step
// the exact products summed in f64 in ascending `k` onto the accumulator and
// rounded once to f32. Fences, commits and waits have nothing to order.
struct GdnTc {
  std::vector<float> tm = std::vector<float>(128 * 512);

  static uint32_t lane(uint32_t t) { return 32 * ((t / 32) % 4) + t % 32; }
  static float half(const uint32_t* words, uint32_t i) {
    uint16_t h;
    std::memcpy(&h, reinterpret_cast<const unsigned char*>(words) + 2 * i, 2);
    return gdnc::bf16_value(h);
  }

  template <class Par, class S>
  void init(const Par&, S&, uint32_t) {
    std::fill(tm.begin(), tm.end(), std::numeric_limits<float>::quiet_NaN());
  }
  template <class Par, class S>
  void finish(const Par&, S&, uint32_t) {}
  void before_sync() const {}
  void after_sync() const {}
  void proxy_fence() const {}
  void st_done() const {}
  void commit(uint32_t, uint64_t&) const {}
  void wait(uint32_t, uint64_t&) const {}
  void clock_start() const {}
  void clock_mark(uint32_t) const {}
  void clock_flush(uint64_t*, uint32_t, uint32_t) const {}

  void ld16(uint32_t t, uint32_t col, float (&v)[16]) const {
    for (uint32_t j = 0; j < 16; ++j) v[j] = tm[lane(t) * 512 + col + j];
  }
  void st16(uint32_t t, uint32_t col, const float (&v)[16]) {
    for (uint32_t j = 0; j < 16; ++j) tm[lane(t) * 512 + col + j] = v[j];
  }

  template <uint32_t kM, uint32_t kN, uint32_t kK>
  void mma(uint32_t t, uint32_t col, const uint32_t* a, const uint32_t* b, bool accumulate) {
    if (t != 0) return;
    for (uint32_t m = 0; m < kM; ++m)
      for (uint32_t n = 0; n < kN; ++n) {
        float& d = tm[gdnc::acc_lane<kM>(m) * 512 + col + n];
        float acc = accumulate ? d : 0.0f;
        for (uint32_t k0 = 0; k0 < kK; k0 += 16) {
          double sum = acc;
          for (uint32_t k = k0; k < k0 + 16; ++k)
            sum += static_cast<double>(half(a, gdnc::half_at<kM>(m, k))) *
                   static_cast<double>(half(b, gdnc::half_at<kN>(n, k)));
          acc = static_cast<float>(sum);
        }
        d = acc;
      }
  }
};

template <uint32_t kNv>
void host_gdn_chunk(const Qw4GdnChunkParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<gdnc::Shared<kNv>>();
  std::unique_ptr<gdnc::Fetch<kNv>[]> f(new gdnc::Fetch<kNv>[gdnc::kThreads]);
  GdnTc tc;
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      gdnc::chunk_body<kNv>(*p, x, y, *sh, GdnPar{}, tc,
                            [&](uint32_t t) -> gdnc::Fetch<kNv>& { return f[t]; });
    }
}

}  // namespace

extern "C" {

void qwen4_host_ngram_gather(const Qw4NgramGatherParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::ngram_gather_thread(*p, x, y, t); });
}

void qwen4_host_ngram_gate(const Qw4NgramGateParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::NgramGateShared>();
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::ngram_gate_block(*p, y, x, kParUnit, *sh);
    }
}

void qwen4_host_ngram_inject(const Qw4NgramInjectParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::ngram_inject_thread<false>(*p, x, y, t); });
}

void qwen4_host_mix_in(const Qw4MixInParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::MixInShared>();
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::mix_in_block(*p, y, x, kParUnit, *sh);
    }
}

// `eidola_qwen4_mix_in_rows`'s entry: a half-warp a (row, stream), eight a
// CTA, numbered row by row.
void qwen4_host_mix_in_rows(const Qw4MixInParams* p, uint32_t gx, uint32_t) {
  q4k::MixInRowsShared sh[kWarps][2];
  const uint64_t items = static_cast<uint64_t>(p->rows) * p->streams;
  for (uint32_t x = gx; x-- > 0;) {
    garbage(&sh);
    for (uint32_t w = kWarps; w-- > 0;) {
      const uint64_t item0 = static_cast<uint64_t>(x) * q4k::kMixRowsItems + 2 * w;
      if (item0 >= items) continue;
      q4k::mix_in_rows(*p, item0, qwk::WarpPar{}, sh[w]);
    }
  }
}

// `eidola_qwen4_mix_in_vec`'s entry: a block a row.
void qwen4_host_mix_in_vec(const Qw4MixInParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::VecShared>();
  const ds::Par par{q4k::kVecThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::mix_in_vec(*p, x, par, *sh);
  }
}

void qwen4_host_mix_act(const Qw4MixActParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) {
                 if (p->rows <= 128) q4k::mix_act_thread<false>(*p, x, y, t);
                 else q4k::mix_act_flat_thread<false>(*p, x, t);
               });
}

void qwen4_host_mix_out(const Qw4MixOutParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads, [&](uint32_t x, uint32_t y, uint32_t t) {
    if (p->rows > 128 && p->streams == 4) q4k::mix_out_vec_thread<false, 4, 4>(*p, x, y, t);
    else q4k::mix_out_thread<false>(*p, x, y, t);
  });
}

// `eidola_qwen4_skinny_mixer`'s entry, its GEMM the exact BF16 linear's
// (`linear_thread`: `u = bf16(pinned_dot)`), as `HostDevice` computes every
// fast BF16 projection: per block the activations and β from every thread,
// then each warp's tile of `u` and its outputs.
void qwen4_host_mixer_up(const Qw4MixerUpParams* p, uint32_t gx, uint32_t) {
  const uint32_t k = p->act.rank;
  std::vector<uint16_t> a(q4k::kMixerRows * k);
  uint16_t u[q4k::kMixerTile][q4k::kMixerRows];
  for (uint32_t bx = gx; bx-- > 0;) {
    std::memset(a.data(), kGarbage, a.size() * sizeof(uint16_t));
    for (uint32_t t = q4k::kMixerThreads; t-- > 0;) {
      for (uint32_t r = 0; r < p->act.rows; ++r) {
        q4k::mixer_act_cols(p->act, r, t, [&](uint32_t col, uint16_t bits) {
          if (col < k) a[r * k + col] = bits;
        });
      }
      if (bx == 0) {
        for (uint32_t r = 0; r < p->act.rows; ++r) q4k::mixer_beta(p->act, r, t);
      }
    }
    for (uint32_t w = q4k::kMixerWarps; w-- > 0;) {
      const uint32_t tile = bx * q4k::kMixerWarps + w;
      garbage(&u);
      for (uint32_t j = 0; j < q4k::kMixerTile; ++j) {
        const uint16_t* wr = p->w + static_cast<uint64_t>(q4k::mixer_up_row(*p, tile, j)) * k;
        for (uint32_t r = 0; r < p->act.rows; ++r) {
          u[j][r] = ds::bf16_store(ds::bf16_round(qwk::pinned_dot_bf16(&a[r * k], wr, k)));
        }
      }
      for (uint32_t lane = q4k::kWarp; lane-- > 0;) {
        for (uint32_t o = lane; o < q4k::mixer_elements(*p) * q4k::kMixerRows; o += q4k::kWarp) {
          uint32_t row, i;
          if (!q4k::mixer_output(*p, tile, o, row, i)) continue;
          float hn[QW4_STREAMS_MAX];
          q4k::mixer_hn(*p, row, i, hn);
          q4k::mixer_store(*p, o, row, i, u, hn);
        }
      }
    }
  }
}

// `eidola_qwen4_dn_norm`'s entry: a warp a (row, head), four a CTA, numbered
// row by row over the grid's x.
void qwen4_host_dn_norm(const QwDnNormParams* p, uint32_t gx, uint32_t) {
  qwk::DnNormShared sh[qwk::kDnNormItems];
  for (uint32_t x = gx; x-- > 0;) {
    garbage(&sh);
    for (uint32_t w = qwk::kDnNormItems; w-- > 0;) {
      const uint64_t item = static_cast<uint64_t>(x) * qwk::kDnNormItems + w;
      if (item >= static_cast<uint64_t>(p->rows) * p->v_heads) continue;
      q4k::dn_norm_item<false>(*p, static_cast<uint32_t>(item / p->v_heads),
                        static_cast<uint32_t>(item % p->v_heads), qwk::WarpPar{}, sh[w]);
    }
  }
}

void qwen4_host_dn_widen(const Qw4DnWidenParams* p, uint32_t gx, uint32_t) {
  for (uint32_t x = gx; x-- > 0;)
    for (uint32_t t = q4k::kBlockThreads; t-- > 0;) q4k::dn_widen_thread(*p, x, t);
}

// `eidola_qwen4_dn_in`'s entry: every (position, key head) block before any
// copy block, so that a block reading a staged row would read what the buffer
// held before the launch, not the copy's row.
void qwen4_host_dn_in(const Qw4DnInParams* p, uint32_t gx, uint32_t) {
  const ds::Par par{q4k::kBlockThreads, true};
  const uint32_t prep = q4k::dn_in_prep_blocks(*p);
  q4k::DnInShared sh;
  for (uint32_t x = prep < gx ? prep : gx; x-- > 0;) {
    garbage(&sh);
    q4k::dn_in_block<false>(*p, x / p->prep.k_heads, x % p->prep.k_heads, par, sh);
  }
  for (uint32_t x = gx; x-- > prep;) q4k::dn_in_copy(*p, x - prep, par);
}

// `eidola_qwen4_dn_out`'s entry: its copy blocks, then its norm blocks, a warp
// a (row, head).
void qwen4_host_dn_out(const Qw4DnOutParams* p, uint32_t gx, uint32_t) {
  const ds::Par par{q4k::kBlockThreads, true};
  const uint32_t copies = q4k::dn_out_copy_blocks(*p);
  qwk::DnNormShared sh[qwk::kDnNormItems];
  for (uint32_t x = gx; x-- > 0;) {
    if (x < copies) {
      q4k::dn_out_copy(*p, x, par);
      continue;
    }
    garbage(&sh);
    for (uint32_t w = qwk::kDnNormItems; w-- > 0;) {
      const uint64_t item = static_cast<uint64_t>(x - copies) * qwk::kDnNormItems + w;
      q4k::dn_out_norm<false>(*p, item, qwk::WarpPar{}, sh[w]);
    }
  }
}

// `eidola_qwen4_dn_in_vec`'s entry: every prep block before any copy block, as
// `qwen4_host_dn_in`.
void qwen4_host_dn_in_vec(const Qw4DnInParams* p, uint32_t gx, uint32_t) {
  const ds::Par par{q4k::kDnVecThreads, true};
  const uint32_t prep = q4k::dn_in_vec_prep_blocks(*p);
  auto sh = std::make_unique<q4k::DnInVecShared>();
  for (uint32_t x = prep < gx ? prep : gx; x-- > 0;) {
    garbage(sh.get());
    q4k::dn_in_vec_block<false>(*p, x, par, *sh);
  }
  for (uint32_t x = gx; x-- > prep;) q4k::dn_in_vec_copy(*p, x - prep, par);
}

// `eidola_qwen4_dn_out_vec`'s entry: its copy blocks, then its norm blocks.
void qwen4_host_dn_out_vec(const Qw4DnOutParams* p, uint32_t gx, uint32_t) {
  const ds::Par par{q4k::kDnVecThreads, true};
  const uint32_t copies = q4k::dn_out_copy_blocks(*p);
  auto sh = std::make_unique<q4k::DnOutVecShared>();
  for (uint32_t x = gx; x-- > 0;) {
    if (x < copies) {
      q4k::dn_out_vec_copy(*p, x, par);
      continue;
    }
    garbage(sh.get());
    q4k::dn_out_vec_norm<false>(*p, x - copies, par, *sh);
  }
}

void qwen4_host_route(const Qw4RouteParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::RouteShared>();
  const ds::Par par{q4k::kRouteThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::route_block(*p, x, par, *sh);
  }
}

// `eidola_qwen4_quant_gather`'s and `eidola_qwen4_swiglu_quant`'s entries: a
// warp an item, four a CTA, numbered over the grid's x.
void qwen4_host_quant_gather(const Qw4QuantGatherParams* p, uint32_t gx, uint32_t) {
  q4k::QuantShared sh[kWarps];
  const uint32_t kb = p->k / QW_BLOCK;
  for (uint32_t x = gx; x-- > 0;) {
    garbage(&sh);
    for (uint32_t w = kWarps; w-- > 0;) {
      const uint64_t item = static_cast<uint64_t>(x) * kWarps + w;
      if (item >= static_cast<uint64_t>(p->rows) * kb) continue;
      q4k::quant_gather_item(*p, static_cast<uint32_t>(item / kb),
                             static_cast<uint32_t>(item % kb), qwk::WarpPar{}, sh[w]);
    }
  }
}

void qwen4_host_swiglu_quant(const Qw4SwigluQuantParams* p, uint32_t gx, uint32_t) {
  q4k::QuantShared sh[kWarps];
  const uint32_t kb = p->inter / QW_BLOCK;
  for (uint32_t x = gx; x-- > 0;) {
    garbage(&sh);
    for (uint32_t w = kWarps; w-- > 0;) {
      const uint64_t item = static_cast<uint64_t>(x) * kWarps + w;
      if (item >= static_cast<uint64_t>(p->pairs) * kb) continue;
      q4k::swiglu_quant_item<false>(*p, static_cast<uint32_t>(item / kb),
                             static_cast<uint32_t>(item % kb), qwk::WarpPar{}, sh[w]);
    }
  }
}

void qwen4_host_lin8_expert(const Qw4Lin8ExpertParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kBlockThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::lin8_expert_thread(*p, x, y, t); });
}

void qwen4_host_moe_finalize_rows(const Qw4MoeFinalizeParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::FinalizeRowsShared>();
  const ds::Par par{q4k::kFinalizeRowsThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::moe_finalize_rows(*p, x, par, *sh);
  }
}

// `eidola_qwen4_moe_finalize_vec`'s entry: a block a row.
void qwen4_host_moe_finalize_vec(const Qw4MoeFinalizeParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::FinalizeVecShared>();
  const ds::Par par{q4k::kVecThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::moe_finalize_vec(*p, x, par, *sh);
  }
}

// `eidola_qwen4_moe_finalize`'s entry: a cluster of `gx` blocks a row, every
// block's gather before any block's copy, the copies before the streams.
void qwen4_host_moe_finalize(const Qw4MoeFinalizeParams* p, uint32_t gx, uint32_t gy) {
  constexpr uint32_t kC = q4k::kFinalizeCluster;
  if (gx != kC) return;
  std::unique_ptr<q4k::FinalizeShared[]> sh(new q4k::FinalizeShared[kC]);
  const ds::Par par{q4k::kFinalizeThreads, true};
  const uint16_t* part[kC];
  for (uint32_t r = 0; r < kC; ++r) part[r] = sh[r].y;
  for (uint32_t y = gy; y-- > 0;) {
    for (uint32_t x = kC; x-- > 0;) garbage(&sh[x]);
    for (uint32_t x = kC; x-- > 0;) q4k::finalize_cluster_gather(*p, y, x, par, sh[x]);
    for (uint32_t x = kC; x-- > 0;) q4k::finalize_cluster_copy(*p, x, par, sh[x], part);
    for (uint32_t x = kC; x-- > 0;) q4k::finalize_cluster_streams(*p, y, x, par, sh[x]);
  }
}

void qwen4_host_moe_groups(const Qw4MoeGroupsParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kBlockThreads, [&](uint32_t x, uint32_t y, uint32_t t) {
    q4k::moe_groups_thread(*p, y, x * q4k::kBlockThreads + t);
  });
}

// `eidola_qwen4_quant_gather_groups`'s entry: the quantiser's blocks, then
// the arrays' blocks.
void qwen4_host_quant_gather_groups(const Qw4GatherGroupsParams* p, uint32_t gx, uint32_t) {
  const uint64_t items = static_cast<uint64_t>(p->gather.rows) * (p->gather.k / QW_BLOCK);
  const uint32_t gather = static_cast<uint32_t>((items + kWarps - 1) / kWarps);
  const uint32_t per = (p->groups.experts + q4k::kBlockThreads - 1) / q4k::kBlockThreads;
  (void)gx;
  qwen4_host_quant_gather(&p->gather, gather, 1);
  qwen4_host_moe_groups(&p->groups, per, p->groups.gemms);
}

void qwen4_host_index_raw(const Qw4IndexKeyParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kBlockThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::index_raw_thread(*p, x, y, t); });
}

void qwen4_host_index_compress(const Qw4IndexKeyParams* p, uint32_t gx, uint32_t) {
  q4k::IndexCompressShared sh;
  const ds::Par par{q4k::kBlockThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(&sh);
    q4k::index_compress_block(*p, x, par, sh);
  }
}

void qwen4_host_index_score(const Qw4IndexScoreParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::ScoreShared>();
  const ds::Par par{q4k::kScoreThreads, true};
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::index_score_block(*p, x, gx, y, par, *sh);
    }
}

void qwen4_host_index_score_groups(const Qw4IndexScoreParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::ScoreGroupsShared>();
  const ds::Par par{q4k::kScoreThreads, true};
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::index_score_groups_block(*p, x, gx, y, par, *sh);
    }
}

void qwen4_host_index_select(const Qw4IndexSelectParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::SelectShared>();
  const ds::Par par{q4k::kSelectThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::index_select_block(*p, x, par, *sh);
  }
}

void qwen4_host_list_pages(const Qw4ListPagesParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4k::ListPagesShared>();
  const ds::Par par{q4k::kBlockThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4k::list_pages_block(*p, x, par, *sh);
  }
}

void qwen4_host_attend_pages(const Qw4AttendPagesParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::PagesAttnShared>();
  const ds::Par par{q4k::kElementThreads, true};
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::attend_pages_block(*p, y, x, par, *sh);
    }
}


// `eidola_qwen4_dn_rec`'s entry, and its short form's: the same bits.
void qwen4_host_dn_rec(const QwDnRecParams* p, uint32_t gx, uint32_t gy) {
  host_dn_rec_fast<false>(p, gx, gy);
}

// `eidola_qwen4_dn_rec_reversed`'s entry.
void qwen4_host_dn_rec_reversed(const QwDnRecParams* p, uint32_t gx, uint32_t gy) {
  host_dn_rec_fast<true>(p, gx, gy);
}

// `eidola_qwen4_sample`'s entry: a block a row.
void qwen4_host_sample(const Qw4SampleParams* p, uint32_t gx, uint32_t) {
  auto sh = std::make_unique<q4s::SampleShared>();
  const ds::Par par{q4s::kThreads, true};
  for (uint32_t x = gx; x-- > 0;) {
    garbage(sh.get());
    q4s::sample_block(*p, x, par, *sh);
  }
}

// The fast sampler's exponential over `n` inputs, for the tests that hold it to
// `qwen4::sampler::fexp` bit for bit.
void qwen4_host_sample_fexp(const float* x, float* out, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) out[i] = q4s::fexp(x[i]);
}

// `eidola_qwen4_sample_decide`'s entry: a thread a sequence.
void qwen4_host_sample_decide(const Qw4SampleDecideParams* p, uint32_t gx, uint32_t) {
  element_grid(gx, 1, q4s::kDecideThreads, [&](uint32_t x, uint32_t, uint32_t t) {
    q4s::decide_thread(*p, x * q4s::kDecideThreads + t);
  });
}

// `eidola_qwen4_gdn_chunk_v128`'s, `_v64`'s and `_v32`'s entries: the value
// slice width is the grid's blocks a piece.
void qwen4_host_gdn_chunk(const Qw4GdnChunkParams* p, uint32_t gx, uint32_t gy) {
  const uint32_t slices = p->piece_count == 0 ? 1 : gx / p->piece_count;
  if (slices == 4) {
    host_gdn_chunk<32>(p, gx, gy);
  } else if (slices == 2) {
    host_gdn_chunk<64>(p, gx, gy);
  } else {
    host_gdn_chunk<128>(p, gx, gy);
  }
}

}  // extern "C"
