// The Qwen4 fast profile's DeltaNet recurrence (`qwen4_dn_rec.cuh`): the
// token recurrence, left to right, per sequence and value head, in the grid,
// thread layout and staging of the recurrence Qwen4 shares with Qwen3.8
// (`qwen_deltanet.cu`), each product fused into the sum it joins. Block `x`
// owns sequence `x / slices` and value columns `32 · (x % slices) ..` of value
// head `y`; four threads share a column, each holding 32 of its state values
// across tokens. One kernel serves a prefill, a decode, a draft check and a
// fold (`QwDnSeq`).
//
// Built without contraction: its SASS's fused multiply-adds are the ones
// `qwen4_dn_rec.cuh` writes (`tests/manifest.rs`).

#include "eidola_kernel.cuh"
#include "qwen4_dn_rec.cuh"
#include "qwen4_pdl.cuh"

namespace {

// Steps 2 and 1 of a column's tree across its four threads, then the +0 tail.
__device__ __forceinline__ float group_sum(float part, uint32_t l) {
  part = qwk::dn_tree_step(part, __shfl_xor_sync(0xffffffffu, part, 2), l, 2);
  part = qwk::dn_tree_step(part, __shfl_xor_sync(0xffffffffu, part, 1), l, 1);
  return part + 0.0f;
}

// `group_sum` of two partials, their shuffles side by side.
__device__ __forceinline__ void group_sum2(float& a, float& b, uint32_t l) {
  const float a2 = __shfl_xor_sync(0xffffffffu, a, 2);
  const float b2 = __shfl_xor_sync(0xffffffffu, b, 2);
  a = qwk::dn_tree_step(a, a2, l, 2);
  b = qwk::dn_tree_step(b, b2, l, 2);
  const float a1 = __shfl_xor_sync(0xffffffffu, a, 1);
  const float b1 = __shfl_xor_sync(0xffffffffu, b, 1);
  a = qwk::dn_tree_step(a, a1, l, 1);
  b = qwk::dn_tree_step(b, b1, l, 1);
  a = a + 0.0f;
  b = b + 0.0f;
}

// The general form: the next chunk fetched into registers while the block runs
// this one, and a position's output taken with the next position's `r`
// (`dn_fma_out_decay`): its query stays staged until then, and the last
// position's output is taken after the loop. Every value is the one the
// position's own step would give.
template <bool kReversed>
__device__ __forceinline__ void rec_general(const QwDnRecParams& p) {
  __shared__ qwk::DnRecShared sh;
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = blockIdx.y;
  const QwDnSeq s = p.seqs[blockIdx.x / slices];
  const uint32_t l = t % qwk::kDnGroup;
  const uint32_t c = t / qwk::kDnGroup;
  const uint32_t j = slice * qwk::kDnCols + c;
  qwk::DnFetch f;
  qwk::dn_rec_fetch(p, s, h, slice, 0, t, f);
  float st[qwk::kDnPer];
  qwk::dn_rec_load(p, s, h, j, l, st);
  qwk::dn_rec_stores(p, s, 0, h, j, l, st);
  qwk::dn_rec_put(f, t, sh, 0);
  __syncthreads();
  // The position whose output is due, and its staged query.
  const float* due = nullptr;
  uint32_t due_at = 0;
  uint32_t b = 0;
  for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk, b ^= 1) {
    const bool more = base + qwk::kDnChunk < s.count;
    if (more) qwk::dn_rec_fetch(p, s, h, slice, base + qwk::kDnChunk, t, f);
    const uint32_t n = s.count - base < qwk::kDnChunk ? s.count - base : qwk::kDnChunk;
    for (uint32_t u = 0; u < n; ++u) {
      const uint32_t i = base + u;
      float r;
      if (due != nullptr) {
        float o;
        q4k::dn_fma_out_decay<kReversed>(st, due, sh.k[b][u][l], sh.alpha[b][u], o, r);
        group_sum2(o, r, l);
        if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + due_at, h, j, o);
      } else {
        float x[qwk::kDnPer];
        qwk::dn_row(sh.k[b][u][l], x);
        r = group_sum(q4k::dn_fma_decay<kReversed>(st, x, sh.alpha[b][u]), l);
      }
      {
        float x[qwk::kDnPer];
        qwk::dn_row(sh.k[b][u][l], x);
        q4k::dn_fma_update(st, x, sh.v[b][u][c], sh.beta[b][u], r);
      }
      due = i >= s.out_from ? sh.q[b][u][l] : nullptr;
      due_at = i;
      qwk::dn_rec_stores(p, s, i + 1, h, j, l, st);
    }
    // The next chunk goes into the previous chunk's buffer, whose last query
    // this chunk's first position read: every thread past that read first.
    if (more) {
      if (base > 0) __syncthreads();
      qwk::dn_rec_put(f, t, sh, b ^ 1);
    }
    __syncthreads();
  }
  if (due != nullptr) {
    float x[qwk::kDnPer];
    qwk::dn_row(due, x);
    const float o = group_sum(q4k::dn_fma_partial<kReversed>(st, x), l);
    if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + due_at, h, j, o);
  }
}

}  // namespace

// Four blocks a multiprocessor (at most 128 registers a thread).
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 4)
    eidola_qwen4_dn_rec(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  rec_general<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));

// The short form: the general form's steps in the same order, each chunk
// staged before it runs, at twice the blocks an SM (`qwen_deltanet.cu`'s short
// form). Every value is the general form's, bit for bit.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 6)
    eidola_qwen4_dn_rec_short(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  __shared__ qwk::DnRecShared sh;
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = blockIdx.y;
  const QwDnSeq& s = p.seqs[blockIdx.x / slices];
  const uint32_t l = t % qwk::kDnGroup;
  const uint32_t c = t / qwk::kDnGroup;
  const uint32_t j = slice * qwk::kDnCols + c;
  float st[qwk::kDnPer];
  qwk::dn_rec_load(p, s, h, j, l, st);
  qwk::dn_rec_stores(p, s, 0, h, j, l, st);
  for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk) {
    {
      qwk::DnFetch f;
      qwk::dn_rec_fetch(p, s, h, slice, base, t, f);
      if (base > 0) __syncthreads();
      qwk::dn_rec_put(f, t, sh, 0);
    }
    __syncthreads();
    const uint32_t n = s.count - base < qwk::kDnChunk ? s.count - base : qwk::kDnChunk;
    for (uint32_t u = 0; u < n; ++u) {
      const uint32_t i = base + u;
      const float r = group_sum(q4k::dn_fma_decay(st, sh.k[0][u][l], sh.alpha[0][u]), l);
      q4k::dn_fma_update(st, sh.k[0][u][l], sh.v[0][u][c], sh.beta[0][u], r);
      if (i >= s.out_from) {
        const float o = group_sum(q4k::dn_fma_partial(st, sh.q[0][u][l]), l);
        if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + i, h, j, o);
      }
      qwk::dn_rec_stores(p, s, i + 1, h, j, l, st);
    }
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_short, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));

// The general form with each lane's terms fused in descending order: not the
// recurrence's arithmetic, for the device test alone.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 4)
    eidola_qwen4_dn_rec_reversed(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  rec_general<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_reversed, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));
