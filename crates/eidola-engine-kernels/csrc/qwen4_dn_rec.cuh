// The Qwen4 fast profile's DeltaNet recurrence: one source for the device
// (`qwen4_dn_rec.cu`) and for the host check (`eidola-engine-cuda`'s
// `oracle/qwen4_launch_host.cc`).
//
// It is `qwen_ops.cuh`'s token recurrence (`deltanet::recurrent_step`), with
// that body's staging, thread layout, lanes, tree and stores, and one change of
// arithmetic: a product and the sum it joins are one fused multiply-add,
// rounded once. Per position, with the state `S` decayed by `α`:
//
//   r_j  = Σ_i S_ij k_i      each lane's terms fused into it from +0 in
//                            ascending i, the lanes through the same tree
//   δ_j  = (v_j − r_j)·β     rounded as the exact form
//   S_ij = fma(k_i, δ_j, S_ij)
//   o_j  = Σ_i S_ij q_i      as r_j
//
// The decay stays a rounded product. Every value is a function of the
// position's inputs and the state before it, whichever form runs it and
// however a sequence's positions are split between launches, as the exact
// form's are. The image is built without contraction, so its only fused
// multiply-adds are the ones written here.
#pragma once

#include "qwen_ops.cuh"

#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

namespace q4k {

// `a · b + c` rounded once.
DS_FN float dn_fma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

// Thread `l`'s lanes of the dot of `st` and the row `x` (both its values
// `i = l + 4n`): lane `a` takes the terms `n = 4m + a`, each fused into it from
// +0 in ascending `m` (descending with `kReversed`, the order no step runs: the
// device test's check that the order shows), then the tree's steps 8 and 4.
template <bool kReversed = false>
DS_FN float dn_fma_partial(const float* st, const float* x) {
  constexpr uint32_t kTerms = qwk::kDnPer / 4;
  float acc[4];
  QW_UNROLL
  for (uint32_t a = 0; a < 4; ++a) acc[a] = 0.0f;
  QW_UNROLL
  for (uint32_t s = 0; s < kTerms; ++s) {
    const uint32_t m = kReversed ? kTerms - 1 - s : s;
    QW_UNROLL
    for (uint32_t a = 0; a < 4; ++a) acc[a] = dn_fma(st[4 * m + a], x[4 * m + a], acc[a]);
  }
  return (acc[0] + acc[2]) + (acc[1] + acc[3]);
}

// Decay the state by `alpha`, then the partial of `r = Σ_i S_ij k_i`.
template <bool kReversed = false>
DS_FN float dn_fma_decay(float* st, const float* k, float alpha) {
  QW_UNROLL
  for (uint32_t n = 0; n < qwk::kDnPer; ++n) st[n] = st[n] * alpha;
  return dn_fma_partial<kReversed>(st, k);
}

// The output partial of the position before (its query `q`, the state before
// this position's decay) and this position's partial of `r` (its key `k`, the
// state decayed by `alpha`), in one pass: each `dn_fma_partial`'s lanes in its
// order, so that each equals `dn_fma_partial`'s and `dn_fma_decay`'s. The two
// dots share no operation, so the general form takes a position's output with
// the next position's `r` rather than after its own update.
template <bool kReversed = false>
DS_FN void dn_fma_out_decay(float* st, const float* q, const float* k, float alpha, float& out,
                            float& r) {
  constexpr uint32_t kTerms = qwk::kDnPer / 4;
  float ao[4];
  float ar[4];
  QW_UNROLL
  for (uint32_t a = 0; a < 4; ++a) {
    ao[a] = 0.0f;
    ar[a] = 0.0f;
  }
  QW_UNROLL
  for (uint32_t s = 0; s < kTerms; ++s) {
    const uint32_t m = kReversed ? kTerms - 1 - s : s;
    float qv[4];
    float kv[4];
    qwk::dn_load4(q + 4 * m, qv);
    qwk::dn_load4(k + 4 * m, kv);
    QW_UNROLL
    for (uint32_t a = 0; a < 4; ++a) {
      float& v = st[4 * m + a];
      ao[a] = dn_fma(v, qv[a], ao[a]);
      v = v * alpha;
      ar[a] = dn_fma(v, kv[a], ar[a]);
    }
  }
  out = (ao[0] + ao[2]) + (ao[1] + ao[3]);
  r = (ar[0] + ar[2]) + (ar[1] + ar[3]);
}

// `δ = (v_j − r)·β` and `S_ij ← fma(k_i, δ, S_ij)`.
DS_FN void dn_fma_update(float* st, const float* k, float vj, float beta, float r) {
  const float delta = (vj - r) * beta;
  QW_UNROLL
  for (uint32_t n = 0; n < qwk::kDnPer; ++n) st[n] = dn_fma(k[n], delta, st[n]);
}

}  // namespace q4k
