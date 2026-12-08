// The Qwen4 fast profile's DeltaNet recurrence (`qwen4_dn_rec.cuh`). Every
// state element stays resident across a sequence's fold and output positions,
// with the same fused terms, rounded decay and sixteen-part reduction tree.
// Short-form block x owns sequence x / slices and 32 adjacent columns of head y.
// The general form numbers blocks sequence first, then head and column slice,
// distributing long folds across the device before neighboring short runs.
//
// The general form shares each column across four threads and overlaps input
// chunks. The short forms coalesce state movement across columns: four warps own the four
// partials, or one warp owns complete columns for many concurrent sequences.
// Original entries remain available for direct bit comparisons on the device.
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

// ---- asynchronous copies ----

__device__ __forceinline__ uint32_t shared_at(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Four bytes from `src` to `dst`, or zeros when `!ok` (`src` is then not read).
__device__ __forceinline__ void copy4(float* dst, const float* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(shared_at(dst)), "l"(src),
               "r"(ok ? 4u : 0u)
               : "memory");
}

// Sixteen bytes, both addresses 16-byte aligned; zeros when `!ok`.
__device__ __forceinline__ void copy16(float* dst, const float* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_at(dst)), "l"(src),
               "r"(ok ? 16u : 0u)
               : "memory");
}

__device__ __forceinline__ void copies_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Every copy this thread issued has landed; a barrier after it shows them to
// the block.
__device__ __forceinline__ void copies_wait() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// ---- staging ----

// `kBufs` chunks' keys, queries, values and gates, laid out as
// `qwk::DnRecShared`'s buffers.
template <uint32_t kBufs>
struct QW_ALIGN16 RecStage {
  float k[kBufs][qwk::kDnChunk][qwk::kDnGroup][qwk::kDnRow];
  float q[kBufs][qwk::kDnChunk][qwk::kDnGroup][qwk::kDnRow];
  float v[kBufs][qwk::kDnChunk][qwk::kDnCols];
  float alpha[kBufs][qwk::kDnChunk];
  float beta[kBufs][qwk::kDnChunk];
};

// Thread `t`'s copies of the chunk of positions `base ..` (relative) of
// column block `slice` into buffer `b`: `dn_rec_fetch`'s reads to
// `dn_rec_put`'s places, zeros past the sequence's positions or `v_dim` (a
// copy of such a value names the key array's first, and reads nothing).
template <uint32_t kBufs>
__device__ __forceinline__ void stage_chunk(const QwDnRecParams& p, const QwDnSeq& s, uint32_t h,
                                            uint32_t slice, uint32_t base, uint32_t t,
                                            RecStage<kBufs>& sh, uint32_t b) {
  const uint32_t kh = h / (p.v_heads / p.k_heads);
  QW_UNROLL
  for (uint32_t r = 0; r < qwk::kDnQuadLoads; ++r) {
    const uint32_t x = t + r * qwk::kDnThreads;
    const uint32_t u = x / qwk::kDnQuads;
    const uint32_t c = x % qwk::kDnQuads;
    const bool ok = base + u < s.count;
    const uint64_t at =
        ok ? (static_cast<uint64_t>(s.first + base + u) * p.k_heads + kh) * qwk::kKeyDim + c * 4
           : 0;
    QW_UNROLL
    for (uint32_t e = 0; e < 4; ++e) {
      copy4(&sh.k[b][u][e][c], p.k + (ok ? at + e : 0), ok);
      copy4(&sh.q[b][u][e][c], p.q + (ok ? at + e : 0), ok);
    }
  }
  QW_UNROLL
  for (uint32_t r = 0; r < qwk::kDnValueLoads; ++r) {
    const uint32_t x = t + r * qwk::kDnThreads;
    const uint32_t u = x / qwk::kDnCols;
    const uint32_t j = slice * qwk::kDnCols + x % qwk::kDnCols;
    const bool ok = base + u < s.count && j < p.v_dim;
    const uint64_t at =
        ok ? (static_cast<uint64_t>(s.first + base + u) * p.v_heads + h) * p.v_dim + j : 0;
    copy4(&sh.v[b][u][x % qwk::kDnCols], ok ? p.v + at : p.k, ok);
  }
  if (t < qwk::kDnChunk) {
    const bool ok = base + t < s.count;
    const uint64_t vh = ok ? static_cast<uint64_t>(s.first + base + t) * p.v_heads + h : 0;
    copy4(&sh.alpha[b][t], ok ? p.alpha + vh : p.k, ok);
    copy4(&sh.beta[b][t], ok ? p.beta + vh : p.k, ok);
  }
}

// The general form's staged chunks in flight: the one running, the next one
// landing, and the one before, whose last query the running chunk's first
// position reads.
constexpr uint32_t kGeneralBufs = 3;

// The general form: the next chunk staged while the block runs this one, and
// a position's output taken with the next position's `r` (`dn_fma_out_decay`):
// its query stays staged until then, and the last position's output is taken
// after the loop. Chunk `n + 1` goes into the buffer chunk `n − 2` took: every
// read of it, the last by chunk `n − 1`'s first position, came before the
// barrier that ended chunk `n − 1`, so one barrier a chunk suffices. Every
// value is the one the position's own step would give.
template <bool kReversed, bool kSequenceMajor = false>
__device__ __forceinline__ void rec_general(const QwDnRecParams& p) {
  __shared__ RecStage<kGeneralBufs> sh;
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint64_t item = static_cast<uint64_t>(blockIdx.y) * p.seq_count + blockIdx.x / slices;
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = kSequenceMajor ? static_cast<uint32_t>(item % p.v_heads) : blockIdx.y;
  const uint32_t seq = kSequenceMajor ? static_cast<uint32_t>(item / p.v_heads) : blockIdx.x / slices;
  const QwDnSeq s = p.seqs[seq];
  const uint32_t l = t % qwk::kDnGroup;
  const uint32_t c = t / qwk::kDnGroup;
  const uint32_t j = slice * qwk::kDnCols + c;
  stage_chunk(p, s, h, slice, 0, t, sh, 0);
  copies_commit();
  float st[qwk::kDnPer];
  qwk::dn_rec_load(p, s, h, j, l, st);
  qwk::dn_rec_stores(p, s, 0, h, j, l, st);
  copies_wait();
  __syncthreads();
  // The position whose output is due, and its staged query.
  const float* due = nullptr;
  uint32_t due_at = 0;
  uint32_t b = 0;
  for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk) {
    const bool more = base + qwk::kDnChunk < s.count;
    const uint32_t next = b + 1 == kGeneralBufs ? 0 : b + 1;
    if (more) {
      stage_chunk(p, s, h, slice, base + qwk::kDnChunk, t, sh, next);
      copies_commit();
    }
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
    if (more) {
      copies_wait();
      __syncthreads();
    }
    b = next;
  }
  if (due != nullptr) {
    float x[qwk::kDnPer];
    qwk::dn_row(due, x);
    const float o = group_sum(q4k::dn_fma_partial<kReversed>(st, x), l);
    if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + due_at, h, j, o);
  }
}

// ---- the short form's state tile ----

// A block's state as a tile: its 128 rows' 32 columns, row `i`'s column `c`
// at `c ^ 8·(i mod 4)`. A column group's thread `l` reads rows `l + 4n`, so the
// warp's 32 reads of one `n` fall in 32 banks; a 16-byte quad stays whole.
struct QW_ALIGN16 RecShort {
  RecStage<1> stage;
  float tile[qwk::kKeyDim][qwk::kDnCols];
};

// Row `i`'s quad `quad` (columns `4·quad ..`) in the tile.
__device__ __forceinline__ float* tile_quad(RecShort& sh, uint32_t i, uint32_t quad) {
  return &sh.tile[i][4 * (quad ^ (2 * (i % 4)))];
}

// Whether a state image at `addr` moves in 16-byte quads: its rows' column
// blocks aligned and whole.
__device__ __forceinline__ bool tile_vec(const QwDnRecParams& p, uint64_t addr) {
  return p.v_dim % 4 == 0 && (addr + p.state_offset) % 16 == 0;
}

// Thread `t`'s copies of the sequence's source state into the tile:
// `dn_rec_load`'s values, zeros for no source or a column past `v_dim` (a copy
// of such a column names its own address, aligned, and reads nothing).
__device__ __forceinline__ void tile_load(const QwDnRecParams& p, const QwDnSeq& s, uint32_t h,
                                          uint32_t slice, uint32_t t, RecShort& sh) {
  constexpr uint32_t kQuads = qwk::kDnCols / 4;
  constexpr uint32_t kCopies = qwk::kKeyDim * kQuads / qwk::kDnThreads;
  if (s.src == 0) {
    QW_UNROLL
    for (uint32_t m = 0; m < kCopies; ++m) {
      const uint32_t x = t + m * qwk::kDnThreads;
      *reinterpret_cast<float4*>(tile_quad(sh, x / kQuads, x % kQuads)) =
          make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }
  const bool vec = tile_vec(p, s.src);
  const float* src = qwk::dn_state_at(s.src, p.state_offset);
  QW_UNROLL
  for (uint32_t m = 0; m < kCopies; ++m) {
    const uint32_t x = t + m * qwk::kDnThreads;
    const uint32_t i = x / kQuads;
    const uint32_t quad = x % kQuads;
    const uint32_t j0 = slice * qwk::kDnCols + 4 * quad;
    float* dst = tile_quad(sh, i, quad);
    const float* from = src + qwk::dn_state_index(h, i, j0, p.v_dim);
    if (vec) {
      copy16(dst, from, j0 < p.v_dim);
    } else {
      for (uint32_t e = 0; e < 4; ++e) copy4(dst + e, from + e, j0 + e < p.v_dim);
    }
  }
}

// The tile to the state image at `dst`, columns past `v_dim` left unwritten.
__device__ __forceinline__ void tile_store(const QwDnRecParams& p, uint64_t dst, uint32_t h,
                                           uint32_t slice, uint32_t t, RecShort& sh) {
  constexpr uint32_t kQuads = qwk::kDnCols / 4;
  const bool vec = tile_vec(p, dst);
  float* out = qwk::dn_state_at(dst, p.state_offset);
  QW_UNROLL
  for (uint32_t m = 0; m < qwk::kKeyDim * kQuads / qwk::kDnThreads; ++m) {
    const uint32_t x = t + m * qwk::kDnThreads;
    const uint32_t i = x / kQuads;
    const uint32_t quad = x % kQuads;
    const uint32_t j0 = slice * qwk::kDnCols + 4 * quad;
    if (j0 >= p.v_dim) continue;
    const float* from = tile_quad(sh, i, quad);
    float* to = out + qwk::dn_state_index(h, i, j0, p.v_dim);
    if (vec) {
      *reinterpret_cast<float4*>(to) = *reinterpret_cast<const float4*>(from);
    } else {
      for (uint32_t e = 0; e < 4 && j0 + e < p.v_dim; ++e) to[e] = from[e];
    }
  }
}

// After the step that leaves `done` positions run: the stores due then
// (`dn_rec_stores`'s), each through the tile. Whether any is due is the same
// on every thread.
__device__ __forceinline__ void tile_stores(const QwDnRecParams& p, const QwDnSeq& s, uint32_t done,
                                            uint32_t h, uint32_t slice, uint32_t t, uint32_t l,
                                            uint32_t c, const float* st, RecShort& sh) {
  const bool live = s.live != 0 && s.live_after == done;
  bool any = live;
  for (uint32_t w = 0; w < s.writes && w < 4; ++w) any |= s.write_after[w] == done;
  if (!any) return;
  // Every read of the tile before (the source's, or the last stores') is done.
  __syncthreads();
  QW_UNROLL
  for (uint32_t n = 0; n < qwk::kDnPer; ++n) sh.tile[l + 4 * n][c ^ (8 * l)] = st[n];
  __syncthreads();
  if (live) tile_store(p, s.live, h, slice, t, sh);
  for (uint32_t w = 0; w < s.writes && w < 4; ++w) {
    if (s.write_after[w] == done) tile_store(p, s.write_dst[w], h, slice, t, sh);
  }
}

}  // namespace

// The general form stages the sequence record and overlaps adjacent chunks.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 4)
    eidola_qwen4_dn_rec(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  rec_general<false, true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));

// The head-major launch order retained for direct device comparisons.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 4)
    eidola_qwen4_dn_rec_reference(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  rec_general<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_reference, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));

// The short form: the general form's steps in the same order, each chunk
// staged before it runs, at twice the blocks an SM (`qwen_deltanet.cu`'s short
// form), its state read with its first chunk and written after its run, both
// through a tile of 16-byte copies. Every value is the general form's, bit for
// bit.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 6)
    eidola_qwen4_dn_rec_short_reference(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  __shared__ RecShort sh;
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = blockIdx.y;
  const QwDnSeq& s = p.seqs[blockIdx.x / slices];
  const uint32_t l = t % qwk::kDnGroup;
  const uint32_t c = t / qwk::kDnGroup;
  const uint32_t j = slice * qwk::kDnCols + c;
  tile_load(p, s, h, slice, t, sh);
  stage_chunk(p, s, h, slice, 0, t, sh.stage, 0);
  copies_commit();
  copies_wait();
  __syncthreads();
  float st[qwk::kDnPer];
  QW_UNROLL
  for (uint32_t n = 0; n < qwk::kDnPer; ++n) st[n] = sh.tile[l + 4 * n][c ^ (8 * l)];
  tile_stores(p, s, 0, h, slice, t, l, c, st, sh);
  for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk) {
    if (base > 0) {
      // Every read of the last chunk is done.
      __syncthreads();
      stage_chunk(p, s, h, slice, base, t, sh.stage, 0);
      copies_commit();
      copies_wait();
      __syncthreads();
    }
    const uint32_t n = s.count - base < qwk::kDnChunk ? s.count - base : qwk::kDnChunk;
    for (uint32_t u = 0; u < n; ++u) {
      const uint32_t i = base + u;
      const float r = group_sum(
          q4k::dn_fma_decay(st, sh.stage.k[0][u][l], sh.stage.alpha[0][u]), l);
      q4k::dn_fma_update(st, sh.stage.k[0][u][l], sh.stage.v[0][u][c], sh.stage.beta[0][u], r);
      if (i >= s.out_from) {
        const float o = group_sum(q4k::dn_fma_partial(st, sh.stage.q[0][u][l]), l);
        if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + i, h, j, o);
      }
      // A store inside the run (a fold's block boundary) is rare: its scalar form
      // keeps the token loop's registers. The stores after the whole run, a step's
      // live state among them, go through the tile.
      if (i + 1 < s.count) qwk::dn_rec_stores(p, s, i + 1, h, j, l, st);
    }
  }
  if (s.count > 0) tile_stores(p, s, s.count, h, slice, t, l, c, st, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_short_reference, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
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

// Each warp owns one of a column's four partials across 32 adjacent columns.
// State reads and writes are contiguous across the warp; shared partials retain
// the same (0 + 2) + (1 + 3) tree across its four warps.
extern "C" __global__ void __launch_bounds__(qwk::kDnThreads, 5)
    eidola_qwen4_dn_rec_short(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  __shared__ RecStage<1> sh;
  __shared__ float sums[2][4][32];
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = blockIdx.y;
  const QwDnSeq& s = p.seqs[blockIdx.x / slices];
  const uint32_t l = t / 32;
  const uint32_t c = t % 32;
  const uint32_t j = slice * qwk::kDnCols + c;
  float st[qwk::kDnPer];
  qwk::dn_rec_load(p, s, h, j, l, st);
  qwk::dn_rec_stores(p, s, 0, h, j, l, st);
  for (uint32_t base = 0; base < s.count; base += qwk::kDnChunk) {
    if (base > 0) __syncthreads();
    stage_chunk(p, s, h, slice, base, t, sh, 0);
    copies_commit();
    copies_wait();
    __syncthreads();
    const uint32_t n = s.count - base < qwk::kDnChunk ? s.count - base : qwk::kDnChunk;
    for (uint32_t u = 0; u < n; ++u) {
      const uint32_t i = base + u;
      sums[0][l][c] = q4k::dn_fma_decay(st, sh.k[0][u][l], sh.alpha[0][u]);
      __syncthreads();
      const float r = ((sums[0][0][c] + sums[0][2][c]) + (sums[0][1][c] + sums[0][3][c])) + 0.0f;
      q4k::dn_fma_update(st, sh.k[0][u][l], sh.v[0][u][c], sh.beta[0][u], r);
      if (i >= s.out_from) {
        sums[1][l][c] = q4k::dn_fma_partial(st, sh.q[0][u][l]);
        __syncthreads();
        const float o = ((sums[1][0][c] + sums[1][2][c]) + (sums[1][1][c] + sums[1][3][c])) + 0.0f;
        if (l == 0 && j < p.v_dim) qwk::dn_rec_out(p, s.first + i, h, j, o);
      } else {
        __syncthreads();
      }
      qwk::dn_rec_stores(p, s, i + 1, h, j, l, st);
    }
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_short, qwk::kDnThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnRecParams));

namespace {
// A column's sixteen partials in the recurrence's original lane order.
__device__ __forceinline__ float column_dot(const float* st, const float* x) {
  float a[4][4] = {};
  QW_UNROLL
  for (uint32_t m = 0; m < 8; ++m) {
    QW_UNROLL
    for (uint32_t l = 0; l < 4; ++l) {
      QW_UNROLL
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t i = l + 16 * m + 4 * j;
        a[l][j] = q4k::dn_fma(st[i], x[i], a[l][j]);
      }
    }
  }
  float t[4];
  QW_UNROLL
  for (uint32_t l = 0; l < 4; ++l) t[l] = (a[l][0] + a[l][2]) + (a[l][1] + a[l][3]);
  return ((t[0] + t[2]) + (t[1] + t[3])) + 0.0f;
}

struct QW_ALIGN16 ColumnStage {
  float k[8][128];
  float q[8][128];
  float v[8][32];
  float alpha[8];
  float beta[8];
};

__device__ __forceinline__ void column_store(const QwDnRecParams& p, uint64_t dst,
                                             uint32_t h, uint32_t j, const float* st) {
  float* to = reinterpret_cast<float*>(qwk::dn_opaque(
      dst + p.state_offset + qwk::dn_state_index(h, 0, j, p.v_dim) * sizeof(float)));
  const uint64_t stride = qwk::dn_opaque(p.v_dim);
  QW_UNROLL
  for (uint32_t i = 0; i < 128; ++i) {
    *to = st[i];
    to += stride;
  }
}

__device__ __forceinline__ void column_stores(const QwDnRecParams& p, const QwDnSeq& s,
                                              uint32_t done, uint32_t h, uint32_t j,
                                              const float* st) {
  if (j >= p.v_dim) return;
  if (s.live != 0 && s.live_after == done) column_store(p, s.live, h, j, st);
  for (uint32_t w = 0; w < s.writes && w < 4; ++w)
    if (s.write_after[w] == done) column_store(p, s.write_dst[w], h, j, st);
}
}  // namespace

// One warp owns 32 complete columns. The sixteen partial sums of each column
// stay in its thread, preserving their original folds and tree without shuffles.
extern "C" __global__ void __launch_bounds__(32, 8)
    eidola_qwen4_dn_rec_columns(const __grid_constant__ QwDnRecParams p) {
  q4k::pdl_enter();
  __shared__ ColumnStage sh;
  const uint32_t t = threadIdx.x;
  const uint32_t slices = qwk::dn_rec_slices(p.v_dim);
  const uint32_t slice = blockIdx.x % slices;
  const uint32_t h = blockIdx.y;
  const QwDnSeq& s = p.seqs[blockIdx.x / slices];
  const uint32_t j = slice * 32 + t;
  const uint32_t kh = h / (p.v_heads / p.k_heads);
  float st[128];
  if (s.src != 0 && j < p.v_dim) {
    const float* from = qwk::dn_state_at(s.src, p.state_offset) + qwk::dn_state_index(h, 0, j, p.v_dim);
    QW_UNROLL
    for (uint32_t i = 0; i < 128; ++i) st[i] = from[static_cast<uint64_t>(i) * p.v_dim];
  } else {
    QW_UNROLL
    for (uint32_t i = 0; i < 128; ++i) st[i] = 0.0f;
  }
  column_stores(p, s, 0, h, j, st);
  for (uint32_t base = 0; base < s.count; base += 8) {
    if (base > 0) __syncthreads();
    const uint32_t n = s.count - base < 8 ? s.count - base : 8;
    for (uint32_t u = 0; u < n; ++u) {
      const uint64_t at = (static_cast<uint64_t>(s.first + base + u) * p.k_heads + kh) * 128 + 4 * t;
      copy16(&sh.k[u][4 * t], p.k + at, true);
      copy16(&sh.q[u][4 * t], p.q + at, true);
      const uint64_t vi = (static_cast<uint64_t>(s.first + base + u) * p.v_heads + h) * p.v_dim + j;
      copy4(&sh.v[u][t], j < p.v_dim ? p.v + vi : p.k, j < p.v_dim);
    }
    if (t < n) {
      const uint64_t at = static_cast<uint64_t>(s.first + base + t) * p.v_heads + h;
      copy4(&sh.alpha[t], p.alpha + at, true);
      copy4(&sh.beta[t], p.beta + at, true);
    }
    copies_commit();
    copies_wait();
    __syncthreads();
    for (uint32_t u = 0; u < n; ++u) {
      const uint32_t i = base + u;
      QW_UNROLL
      for (uint32_t x = 0; x < 128; ++x) st[x] = st[x] * sh.alpha[u];
      const float r = column_dot(st, sh.k[u]);
      const float delta = (sh.v[u][t] - r) * sh.beta[u];
      QW_UNROLL
      for (uint32_t x = 0; x < 128; ++x) st[x] = q4k::dn_fma(sh.k[u][x], delta, st[x]);
      if (i >= s.out_from) {
        const float o = column_dot(st, sh.q[u]);
        if (j < p.v_dim) qwk::dn_rec_out(p, s.first + i, h, j, o);
      }
      column_stores(p, s, i + 1, h, j, st);
    }
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_rec_columns, 32, 1, 1, 0, 1, 1, 1, sizeof(QwDnRecParams));
