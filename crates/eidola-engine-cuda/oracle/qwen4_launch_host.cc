// The Qwen4 kernels' bodies (`eidola-engine-kernels`' `csrc/qwen4_*.cuh`, the
// C++ a GPU compiles) as a host library: one function per entry, each
// repeating its kernel's entry over the grid the Rust wrapper computed. Blocks
// and threads run in descending order and shared memory starts as garbage, so
// a body that reads what another thread writes inside a phase, or reads shared
// memory it never wrote, shows up. Dev-only: built by the crate's tests with
// the system C++ compiler at `-ffp-contract=off`; never part of the engine.

#include <cstdint>
#include <cstring>
#include <memory>

#include "qwen4_dn_rec.cuh"
#include "qwen4_index.cuh"
#include "qwen4_moe.cuh"
#include "qwen4_ops.cuh"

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
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::ngram_inject_thread(*p, x, y, t); });
}

void qwen4_host_mix_in(const Qw4MixInParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::MixInShared>();
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::mix_in_block(*p, y, x, kParUnit, *sh);
    }
}

void qwen4_host_mix_act(const Qw4MixActParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::mix_act_thread(*p, x, y, t); });
}

void qwen4_host_mix_out(const Qw4MixOutParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kElementThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::mix_out_thread(*p, x, y, t); });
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
      q4k::dn_norm_item(*p, static_cast<uint32_t>(item / p->v_heads),
                        static_cast<uint32_t>(item % p->v_heads), qwk::WarpPar{}, sh[w]);
    }
  }
}

void qwen4_host_dn_widen(const Qw4DnWidenParams* p, uint32_t gx, uint32_t) {
  for (uint32_t x = gx; x-- > 0;)
    for (uint32_t t = q4k::kBlockThreads; t-- > 0;) q4k::dn_widen_thread(*p, x, t);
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
      q4k::swiglu_quant_item(*p, static_cast<uint32_t>(item / kb),
                             static_cast<uint32_t>(item % kb), qwk::WarpPar{}, sh[w]);
    }
  }
}

void qwen4_host_lin8_expert(const Qw4Lin8ExpertParams* p, uint32_t gx, uint32_t gy) {
  element_grid(gx, gy, q4k::kBlockThreads,
               [&](uint32_t x, uint32_t y, uint32_t t) { q4k::lin8_expert_thread(*p, x, y, t); });
}

void qwen4_host_moe_finalize(const Qw4MoeFinalizeParams* p, uint32_t gx, uint32_t gy) {
  auto sh = std::make_unique<q4k::FinalizeShared>();
  const ds::Par par{q4k::kFinalizeThreads, true};
  for (uint32_t y = gy; y-- > 0;) {
    for (uint32_t x = gx; x-- > 0;) {
      garbage(sh.get());
      q4k::moe_finalize_block(*p, x, gx, y, par, *sh);
    }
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
  for (uint32_t x = gx; x-- > 0;)
    for (uint32_t t = q4k::kBlockThreads; t-- > 0;)
      q4k::index_compress_thread(*p, x * q4k::kBlockThreads + t);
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

}  // extern "C"
