// Four-stage, absolute-64-position chunk forward. Factor and output grids
// parallelize across chunks; only the state scan follows the sequence chain.
// Explicit f32 operations and fixed m16n8k8 tiles define the arithmetic.
#include "eidola_kernel.cuh"
#include "qwen4_gdn_prefill.cuh"

namespace {
constexpr int C = 64, D = 128, Threads = 128;

__device__ float tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return __uint_as_float(r);
}

__device__ void mma(float c[4], const float a[4], const float b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])),
        "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])),
        "r"(__float_as_uint(b[0])), "r"(__float_as_uint(b[1])));
}

// All lanes of a warp call this for the same tile. Arbitrary element strides
// allow transposition without materializing another shared-memory matrix.
template <int Products>
__device__ void dot(float c[4], const float* a, int ar, int ak,
                    const float* b, int bk, int bc, int depth) {
  const int group = (threadIdx.x % 32) / 4, lane = threadIdx.x % 4;
  for (int k = 0; k < depth; k += 8) {
    float ah[4], al[4], bh[2], bl[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float x = a[(group + (i % 2) * 8) * ar + (k + lane + (i / 2) * 4) * ak];
      ah[i] = tf32(x);
      if constexpr (Products == 3) al[i] = tf32(x - ah[i]);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      float x = b[(k + lane + i * 4) * bk + group * bc];
      bh[i] = tf32(x);
      if constexpr (Products == 3) bl[i] = tf32(x - bh[i]);
    }
    if constexpr (Products == 3) {
      mma(c, al, bh);
      mma(c, ah, bl);
    }
    mma(c, ah, bh);
  }
}

__device__ int row(int i) { return (threadIdx.x % 32) / 4 + 8 * (i / 2); }
__device__ int col(int i) { return 2 * (threadIdx.x % 4) + i % 2; }
__device__ uint64_t input_row(uint32_t chunk, int r) { return uint64_t(chunk) * C + r; }
__device__ Qw4GdnChunk& chunk(const Qw4GdnPrefillParams& p, uint32_t c, uint32_t h) {
  return static_cast<Qw4GdnChunk*>(p.scratch)[uint64_t(c) * 32 + h];
}

struct Factors {
  float k[C][132], q[C][132], a[C][68], t[C][68], g[C], beta[C];
};

template <int Products>
__device__ void factors(const Qw4GdnPrefillParams& p, Factors& s) {
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t c = blockIdx.x, h = blockIdx.y;
  auto& dst = chunk(p, c, h);
  for (int x = tid; x < C * D; x += Threads) {
    const int r = x / D, d = x % D;
    const uint64_t at = (input_row(c, r) * 16 + h / 2) * D + d;
    s.k[r][d] = p.k[at];
    s.q[r][d] = p.q[at];
  }
  if (tid == 0) {
    float g = 0.0f;
    for (int r = 0; r < C; ++r) {
      const uint64_t at = input_row(c, r) * 32 + h;
      g = g + p.log_decay[at];
      s.g[r] = dst.g[r] = g;
      s.beta[r] = p.beta[at];
    }
  }
  __syncthreads();
  for (int tile = warp; tile < 32; tile += 4) {
    const int m = (tile / 8) * 16, n = (tile % 8) * 8;
    float kk[4] = {}, qk[4] = {};
    dot<Products>(kk, &s.k[m][0], 132, 1, &s.k[n][0], 1, 132, D);
    dot<Products>(qk, &s.q[m][0], 132, 1, &s.k[n][0], 1, 132, D);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = m + row(i), j = n + col(i);
      // Never evaluate the exponential of a masked, positive difference.
      const float decay = j <= r ? expf(s.g[r] - s.g[j]) : 0.0f;
      s.a[r][j] = j < r ? (s.beta[r] * kk[i]) * decay : 0.0f;
      dst.qk[r][j] = j <= r ? qk[i] * decay : 0.0f;
      s.t[r][j] = r == j ? 1.0f : 0.0f;
    }
  }
  __syncthreads();
  // Each thread owns a complete inverse column. Its dependencies are its own
  // earlier stores, so no cross-thread synchronization is needed in the solve.
  if (tid < C) {
    for (int r = tid + 1; r < C; ++r) {
      float v = -s.a[r][tid];
      for (int j = tid + 1; j < r; ++j) v = __fmaf_rn(-s.a[r][j], s.t[j][tid], v);
      s.t[r][tid] = v;
    }
    for (int r = 0; r < C; ++r) dst.inverse[r][tid] = s.t[r][tid];
  }
}

struct Recompute { float t[C][68], b[C][132]; };

template <int Products>
__device__ void recompute(const Qw4GdnPrefillParams& p, Recompute& s) {
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t c = blockIdx.x, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * C; x += Threads) s.t[x / C][x % C] = z.inverse[x / C][x % C];
  for (int which = 0; which < 2; ++which) {
    for (int x = tid; x < C * D; x += Threads) {
      const int r = x / D, d = x % D;
      const uint64_t at = input_row(c, r);
      const float beta = p.beta[at * 32 + h];
      s.b[r][d] = which == 0 ? (beta * expf(z.g[r])) * p.k[(at * 16 + h / 2) * D + d]
                             : beta * p.v[(at * 32 + h) * D + d];
    }
    __syncthreads();
    for (int tile = warp; tile < 64; tile += 4) {
      const int m = (tile / 16) * 16, n = (tile % 16) * 8;
      float v[4] = {};
      dot<Products>(v, &s.t[m][0], 68, 1, &s.b[0][n], 132, 1, C);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (which == 0) z.w[m + row(i)][n + col(i)] = v[i];
        else z.u[m + row(i)][n + col(i)] = v[i];
      }
    }
    __syncthreads();
  }
}

struct Scan { float s[D][24], w[C][132], d[C][24], k[D][68]; };

template <int Products>
__device__ void scan(const Qw4GdnPrefillParams& p, Scan& s) {
  const int tid = threadIdx.x, warp = tid / 32, slice = blockIdx.x % 8;
  const uint32_t seq = blockIdx.x / 8, h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  for (int x = tid; x < D * 16; x += Threads)
    s.s[x / 16][x % 16] = p.initial[state_at + (x / 16) * D + slice * 16 + x % 16];
  __syncthreads();
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = chunk(p, c, h);
    for (int x = tid; x < D * 16; x += Threads)
      z.state[x / 16][slice * 16 + x % 16] = s.s[x / 16][x % 16];
    for (int x = tid; x < C * D; x += Threads) {
      const int r = x / D, d = x % D;
      s.w[r][d] = z.w[r][d];
      s.k[d][r] = expf(z.g[C - 1] - z.g[r]) * p.k[(input_row(c, r) * 16 + h / 2) * D + d];
    }
    __syncthreads();
    for (int tile = warp; tile < 8; tile += 4) {
      const int m = (tile / 2) * 16, n = (tile % 2) * 8;
      float v[4] = {};
      dot<Products>(v, &s.w[m][0], 132, 1, &s.s[0][n], 24, 1, D);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        const float d = z.u[r][slice * 16 + j] - v[i];
        s.d[r][j] = z.delta[r][slice * 16 + j] = d;
      }
    }
    __syncthreads();
    const float gamma = expf(z.g[C - 1]);
    for (int tile = warp; tile < 16; tile += 4) {
      const int m = (tile / 2) * 16, n = (tile % 2) * 8;
      float v[4] = {};
      dot<Products>(v, &s.k[m][0], 68, 1, &s.d[0][n], 24, 1, C);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        s.s[r][j] = gamma * s.s[r][j] + v[i];
      }
    }
    __syncthreads();
  }
  for (int x = tid; x < D * 16; x += Threads)
    p.final_state[state_at + (x / 16) * D + slice * 16 + x % 16] = s.s[x / 16][x % 16];
}

struct Output { float q[C][132], s[D][40], d[C][40], l[C][68]; };

template <int Products>
__device__ void output(const Qw4GdnPrefillParams& p, Output& s) {
  const int tid = threadIdx.x, warp = tid / 32, slice = blockIdx.x % 4;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * D; x += Threads) {
    const int r = x / D, d = x % D;
    s.q[r][d] = expf(z.g[r]) * p.q[(input_row(c, r) * 16 + h / 2) * D + d];
  }
  for (int x = tid; x < D * 32; x += Threads) s.s[x / 32][x % 32] = z.state[x / 32][slice * 32 + x % 32];
  for (int x = tid; x < C * 32; x += Threads) s.d[x / 32][x % 32] = z.delta[x / 32][slice * 32 + x % 32];
  for (int x = tid; x < C * C; x += Threads) s.l[x / C][x % C] = z.qk[x / C][x % C];
  __syncthreads();
  for (int tile = warp; tile < 16; tile += 4) {
    const int m = (tile / 4) * 16, n = (tile % 4) * 8;
    float inter[4] = {}, intra[4] = {};
    dot<Products>(inter, &s.q[m][0], 132, 1, &s.s[0][n], 40, 1, D);
    dot<Products>(intra, &s.l[m][0], 68, 1, &s.d[0][n], 40, 1, C);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = m + row(i), j = slice * 32 + n + col(i);
      const uint64_t at = (input_row(c, r) * 32 + h) * D + j;
      const float v = inter[i] + intra[i];
      p.raw_output[at] = v;
      // Round to BF16, ties to even, and widen back to f32 (serial ABI).
      const uint32_t bits = __float_as_uint(v);
      p.output[at] = __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
  }
}
}  // namespace

#define GDN_ENTRY(Name, Shared, Body)                                                   \
  extern "C" __global__ void __launch_bounds__(Threads)                                \
      eidola_qwen4_gdn_##Name(const __grid_constant__ Qw4GdnPrefillParams p) {           \
    extern __shared__ __align__(16) unsigned char memory[];                             \
    auto& s = *reinterpret_cast<Shared*>(memory);                                       \
    if (p.tf32_products == 3) Body<3>(p, s); else Body<1>(p, s);                        \
  }                                                                                   \
  EIDOLA_KERNEL_META(eidola_qwen4_gdn_##Name, Threads, 1, 1, sizeof(Shared), 1, 1, 1,     \
                     sizeof(Qw4GdnPrefillParams))

GDN_ENTRY(factors, Factors, factors);
GDN_ENTRY(wu, Recompute, recompute);
GDN_ENTRY(scan, Scan, scan);
GDN_ENTRY(output, Output, output);

namespace {
// The asynchronous form overlaps raw global copies with independent gate work.
// Every copy has one writer; the wait and CTA barrier precede shared readers.
template <bool Async>
__device__ void copy_word(float* dst, const float* src) {
  if constexpr (Async) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(address), "l"(src) : "memory");
  } else {
    *dst = *src;
  }
}

template <bool Async>
__device__ void copies_done() {
  if constexpr (Async) {
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  }
  __syncthreads();
}

struct Fragment { float ah[4], al[4], bh[2], bl[2]; };

template <int Products>
__device__ Fragment fragment(const float* a, int ar, int ak,
                            const float* b, int bk, int bc, int k) {
  Fragment f = {};
  const int group = (threadIdx.x % 32) / 4, lane = threadIdx.x % 4;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float x = a[(group + (i % 2) * 8) * ar + (k + lane + (i / 2) * 4) * ak];
    f.ah[i] = tf32(x);
    if constexpr (Products == 3) f.al[i] = tf32(x - f.ah[i]);
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float x = b[(k + lane + i * 4) * bk + group * bc];
    f.bh[i] = tf32(x);
    if constexpr (Products == 3) f.bl[i] = tf32(x - f.bh[i]);
  }
  return f;
}

template <int Products, bool Prefetch>
__device__ void tiled_dot(float c[4], const float* a, int ar, int ak,
                         const float* b, int bk, int bc, int depth) {
  if constexpr (!Prefetch) {
    dot<Products>(c, a, ar, ak, b, bk, bc, depth);
  } else {
    // Two register fragments expose the next shared load before the current
    // MMA chain. Each accumulator still sees ascending K and lo-hi, hi-lo, hi-hi.
    Fragment current = fragment<Products>(a, ar, ak, b, bk, bc, 0);
    for (int k = 0; k < depth; k += 8) {
      Fragment next;
      if (k + 8 < depth) next = fragment<Products>(a, ar, ak, b, bk, bc, k + 8);
      if constexpr (Products == 3) {
        mma(c, current.al, current.bh);
        mma(c, current.ah, current.bl);
      }
      mma(c, current.ah, current.bh);
      if (k + 8 < depth) current = next;
    }
  }
}

struct FactorTiles { float k[C][132], q[16][132], g[C], beta[C]; };

template <int Products, int NT, bool Async>
__device__ void factor_tiles(const Qw4GdnPrefillParams& p, FactorTiles& s) {
  const int tid = threadIdx.x, warp = tid / 32, m = (blockIdx.x % 4) * 16;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * D; x += NT)
    copy_word<Async>(&s.k[x / D][x % D], &p.k[(input_row(c, x / D) * 16 + h / 2) * D + x % D]);
  for (int x = tid; x < 16 * D; x += NT)
    copy_word<Async>(&s.q[x / D][x % D], &p.q[(input_row(c, m + x / D) * 16 + h / 2) * D + x % D]);
  if (tid < C) {
    s.g[tid] = p.log_decay[input_row(c, tid) * 32 + h];
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
  }
  copies_done<Async>();
  // Load gates in parallel, then retain the exact ascending f32 prefix sum.
  if (tid == 0) {
    float g = 0.0f;
    for (int r = 0; r < C; ++r) {
      g = g + s.g[r];
      s.g[r] = g;
    }
  }
  __syncthreads();
  if (m == 0 && tid < C) z.g[tid] = s.g[tid];
  for (int tile = warp; tile < 8; tile += NT / 32) {
    const int n = tile * 8;
    float kk[4] = {}, qk[4] = {};
    tiled_dot<Products, Async>(kk, &s.k[m][0], 132, 1, &s.k[n][0], 1, 132, D);
    tiled_dot<Products, Async>(qk, &s.q[0][0], 132, 1, &s.k[n][0], 1, 132, D);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = m + row(i), j = n + col(i);
      const float decay = j <= r ? expf(s.g[r] - s.g[j]) : 0.0f;
      z.w[r][j] = j < r ? (s.beta[r] * kk[i]) * decay : 0.0f;
      z.qk[r][j] = j <= r ? qk[i] * decay : 0.0f;
    }
  }
}

struct SolveTiles { float a[C][65]; };

template <int Products, int NT, bool Async, bool Uniform = false>
__device__ void solve_tiles(const Qw4GdnPrefillParams& p, SolveTiles& s) {
  constexpr int Columns = NT / 32;
  const int tid = threadIdx.x, lane = tid % 32;
  const int column = (blockIdx.x % (C / Columns)) * Columns + tid / 32;
  auto& z = chunk(p, blockIdx.x / (C / Columns), blockIdx.y);
  for (int x = tid; x < C * C; x += NT)
    copy_word<Async>(&s.a[x % C][x / C], &z.w[x / C][x % C]);
  copies_done<Async>();
  // A warp owns one inverse column and two rows per lane. Broadcasting the
  // newly solved row lets all later rows advance simultaneously. For each
  // element the initial -A and ascending dependent FMAs match substitution.
  float lo = lane > column ? -s.a[column][lane] : (lane == column ? 1.0f : 0.0f);
  float hi = lane + 32 > column ? -s.a[column][lane + 32] : (lane + 32 == column ? 1.0f : 0.0f);
  if constexpr (Uniform) {
    #pragma unroll 4
    for (int j = column + 1; j < 32; ++j) {
      const float solved = __shfl_sync(0xffffffffu, lo, j);
      // Predicated FMAs keep the warp converged at the next broadcast. Each
      // selected row still receives exactly its ascending substitution chain.
      asm volatile("{ .reg .pred p; setp.gt.s32 p, %3, %4; "
                   "@p fma.rn.f32 %0, %1, %2, %0; }"
                   : "+f"(lo) : "f"(-s.a[j][lane]), "f"(solved), "r"(lane), "r"(j));
      hi = __fmaf_rn(-s.a[j][lane + 32], solved, hi);
    }
    // All low rows are already solved when j reaches 32. Splitting at this
    // boundary removes their inactive loads and predicates without skipping
    // any FMA that contributes to an inverse element.
    #pragma unroll 4
    for (int j = column < 32 ? 32 : column + 1; j < C - 1; ++j) {
      const float solved = __shfl_sync(0xffffffffu, hi, j - 32);
      asm volatile("{ .reg .pred p; setp.gt.s32 p, %3, %4; "
                   "@p fma.rn.f32 %0, %1, %2, %0; }"
                   : "+f"(hi) : "f"(-s.a[j][lane + 32]), "f"(solved), "r"(lane + 32), "r"(j));
    }
  } else {
    for (int j = column + 1; j < C; ++j) {
      const float solved = __shfl_sync(0xffffffffu, j < 32 ? lo : hi, j % 32);
      if (lane > j) lo = __fmaf_rn(-s.a[j][lane], solved, lo);
      if (lane + 32 > j) hi = __fmaf_rn(-s.a[j][lane + 32], solved, hi);
    }
  }
  // Transposed A gives contiguous warp reads. Reuse it after every column is
  // solved to coalesce the inverse stores across adjacent columns.
  __syncthreads();
  s.a[lane][tid / 32] = lo;
  s.a[lane + 32][tid / 32] = hi;
  __syncthreads();
  const int first = (blockIdx.x % (C / Columns)) * Columns;
  for (int x = tid; x < C * Columns; x += NT)
    z.inverse[x / Columns][first + x % Columns] = s.a[x / Columns][x % Columns];
}

template <int V>
struct WuTiles { float t[C][68], b[C][V + 8], beta[C], gamma[C]; };

template <int Products, int NT, int V, bool Async>
__device__ void wu_tiles(const Qw4GdnPrefillParams& p, WuTiles<V>& s) {
  const int tid = threadIdx.x, warp = tid / 32, slice = (blockIdx.x % (D / V)) * V;
  const uint32_t c = blockIdx.x / (D / V), h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * C; x += NT)
    copy_word<Async>(&s.t[x / C][x % C], &z.inverse[x / C][x % C]);
  if (tid < C) {
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
    s.gamma[tid] = expf(z.g[tid]);
  }
  copies_done<Async>();
  for (int which = 0; which < 2; ++which) {
    for (int x = tid; x < C * V; x += NT) {
      const int r = x / V, d = slice + x % V;
      const uint64_t at = input_row(c, r);
      copy_word<Async>(&s.b[r][x % V], which == 0 ? &p.k[(at * 16 + h / 2) * D + d]
                                                                : &p.v[(at * 32 + h) * D + d]);
    }
    copies_done<Async>();
    for (int x = tid; x < C * V; x += NT) {
      const int r = x / V, d = x % V;
      s.b[r][d] = which == 0 ? (s.beta[r] * s.gamma[r]) * s.b[r][d] : s.beta[r] * s.b[r][d];
    }
    __syncthreads();
    for (int tile = warp; tile < 4 * (V / 8); tile += NT / 32) {
      const int m = (tile / (V / 8)) * 16, n = (tile % (V / 8)) * 8;
      float v[4] = {};
      tiled_dot<Products, Async>(v, &s.t[m][0], 68, 1, &s.b[0][n], V + 8, 1, C);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (which == 0) z.w[m + row(i)][slice + n + col(i)] = v[i];
        else z.u[m + row(i)][slice + n + col(i)] = v[i];
      }
    }
    __syncthreads();
  }
}

template <int V>
struct ScanTiles { float s[D][V + 8], d[C][V + 8], operand[C][132], g[C]; };

template <int Products, int NT, int V, bool Async>
__device__ void scan_tiles(const Qw4GdnPrefillParams& p, ScanTiles<V>& s) {
  const int tid = threadIdx.x, warp = tid / 32, slice = (blockIdx.x % (D / V)) * V;
  const uint32_t seq = blockIdx.x / (D / V), h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  for (int x = tid; x < D * V; x += NT)
    copy_word<Async>(&s.s[x / V][x % V], &p.initial[state_at + (x / V) * D + slice + x % V]);
  copies_done<Async>();
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = chunk(p, c, h);
    for (int x = tid; x < C * D; x += NT)
      copy_word<Async>(&s.operand[x / D][x % D], &z.w[x / D][x % D]);
    for (int x = tid; x < D * V; x += NT)
      z.state[x / V][slice + x % V] = s.s[x / V][x % V];
    if (tid < C) s.g[tid] = z.g[tid];
    copies_done<Async>();
    for (int tile = warp; tile < 4 * (V / 8); tile += NT / 32) {
      const int m = (tile / (V / 8)) * 16, n = (tile % (V / 8)) * 8;
      float v[4] = {};
      tiled_dot<Products, false>(v, &s.operand[m][0], 132, 1, &s.s[0][n], V + 8, 1, D);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        s.d[r][j] = z.u[r][slice + j] - v[i];
      }
    }
    // W is dead after WS. Reuse its storage for K, keeping the f32 state live.
    __syncthreads();
    for (int x = tid; x < C * D; x += NT)
      copy_word<Async>(&s.operand[x / D][x % D], &p.k[(input_row(c, x / D) * 16 + h / 2) * D + x % D]);
    for (int x = tid; x < C * V; x += NT)
      z.delta[x / V][slice + x % V] = s.d[x / V][x % V];
    // Gate work and delta stores overlap the asynchronous K copy.
    const float gamma = expf(s.g[C - 1]);
    const float decay = tid < C ? expf(s.g[C - 1] - s.g[tid]) : 0.0f;
    __syncthreads();
    if (tid < C) s.g[tid] = decay;
    copies_done<Async>();
    for (int x = tid; x < C * D; x += NT)
      s.operand[x / D][x % D] = s.g[x / D] * s.operand[x / D][x % D];
    __syncthreads();
    for (int tile = warp; tile < 8 * (V / 8); tile += NT / 32) {
      const int m = (tile / (V / 8)) * 16, n = (tile % (V / 8)) * 8;
      float v[4] = {};
      tiled_dot<Products, false>(v, &s.operand[0][m], 1, 132, &s.d[0][n], V + 8, 1, C);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        s.s[r][j] = gamma * s.s[r][j] + v[i];
      }
    }
    __syncthreads();
  }
  for (int x = tid; x < D * V; x += NT)
    p.final_state[state_at + (x / V) * D + slice + x % V] = s.s[x / V][x % V];
}

template <int M, int V>
struct OutputTiles { float a[M][132], b[D][V + 8], gamma[M]; };

template <int Products, int NT, int M, int V, bool Async>
__device__ void output_tiles(const Qw4GdnPrefillParams& p, OutputTiles<M, V>& s) {
  constexpr int Slices = (C / M) * (D / V), Tiles = (M / 16) * (V / 8);
  const int tid = threadIdx.x, warp = tid / 32;
  const int m0 = ((blockIdx.x % Slices) / (D / V)) * M, n0 = (blockIdx.x % (D / V)) * V;
  const uint32_t c = blockIdx.x / Slices, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < M * D; x += NT)
    copy_word<Async>(&s.a[x / D][x % D], &p.q[(input_row(c, m0 + x / D) * 16 + h / 2) * D + x % D]);
  for (int x = tid; x < D * V; x += NT)
    copy_word<Async>(&s.b[x / V][x % V], &z.state[x / V][n0 + x % V]);
  if (tid < M) s.gamma[tid] = expf(z.g[m0 + tid]);
  copies_done<Async>();
  for (int x = tid; x < M * D; x += NT) s.a[x / D][x % D] = s.gamma[x / D] * s.a[x / D][x % D];
  __syncthreads();
  // Each warp retains its inter-chunk accumulators while the same shared
  // allocation is refilled with L and D. No matrix reduction crosses a CTA.
  float inter[(Tiles + NT / 32 - 1) / (NT / 32)][4] = {};
  for (int tile = warp; tile < Tiles; tile += NT / 32) {
    const int m = (tile / (V / 8)) * 16, n = (tile % (V / 8)) * 8;
    tiled_dot<Products, Async>(inter[tile / (NT / 32)], &s.a[m][0], 132, 1, &s.b[0][n], V + 8, 1, D);
  }
  __syncthreads();
  for (int x = tid; x < M * C; x += NT)
    copy_word<Async>(&s.a[x / C][x % C], &z.qk[m0 + x / C][x % C]);
  for (int x = tid; x < C * V; x += NT)
    copy_word<Async>(&s.b[x / V][x % V], &z.delta[x / V][n0 + x % V]);
  copies_done<Async>();
  for (int tile = warp; tile < Tiles; tile += NT / 32) {
    const int m = (tile / (V / 8)) * 16, n = (tile % (V / 8)) * 8;
    float intra[4] = {};
    tiled_dot<Products, Async>(intra, &s.a[m][0], 132, 1, &s.b[0][n], V + 8, 1, C);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint64_t at = (input_row(c, m0 + m + row(i)) * 32 + h) * D + n0 + n + col(i);
      const float v = inter[tile / (NT / 32)][i] + intra[i];
      p.raw_output[at] = v;
      const uint32_t bits = __float_as_uint(v);
      p.output[at] = __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
  }
}
}  // namespace

#define TILED_ENTRY(Name, NT, Shared, ...)                                             \
  extern "C" __global__ void __launch_bounds__(NT)                                     \
      eidola_qwen4_gdn_##Name(const __grid_constant__ Qw4GdnPrefillParams p) {           \
    extern __shared__ __align__(16) unsigned char memory[];                             \
    auto& s = *reinterpret_cast<Shared*>(memory);                                       \
    if (p.tf32_products == 3) { constexpr int Products = 3; __VA_ARGS__; }              \
    else { constexpr int Products = 1; __VA_ARGS__; }                                  \
  }                                                                                   \
  EIDOLA_KERNEL_META(eidola_qwen4_gdn_##Name, NT, 1, 1, sizeof(Shared), 1, 1, 1,          \
                     sizeof(Qw4GdnPrefillParams))

static_assert(sizeof(FactorTiles) == 42752 && sizeof(SolveTiles) == 16640);
static_assert(sizeof(WuTiles<32>) == 28160 && sizeof(WuTiles<16>) == 24064);
static_assert(sizeof(ScanTiles<16>) == 52480 && sizeof(ScanTiles<8>) == 46336);
static_assert(sizeof(OutputTiles<32, 32>) == 37504 && sizeof(OutputTiles<32, 16>) == 29312);
using OutputWide = OutputTiles<32, 32>;
using OutputNarrow = OutputTiles<32, 16>;
TILED_ENTRY(wide256_factors, 256, FactorTiles, (factor_tiles<Products, 256, false>(p, s)));
TILED_ENTRY(wide256_solve, 256, SolveTiles, (solve_tiles<Products, 256, false>(p, s)));
TILED_ENTRY(wide256_wu, 256, WuTiles<32>, (wu_tiles<Products, 256, 32, false>(p, s)));
TILED_ENTRY(wide256_scan, 256, ScanTiles<16>, (scan_tiles<Products, 256, 16, false>(p, s)));
TILED_ENTRY(wide256_output, 256, OutputWide, (output_tiles<Products, 256, 32, 32, false>(p, s)));
TILED_ENTRY(sliced128_factors, 128, FactorTiles, (factor_tiles<Products, 128, false>(p, s)));
TILED_ENTRY(sliced128_solve, 128, SolveTiles, (solve_tiles<Products, 128, false>(p, s)));
TILED_ENTRY(sliced128_wu, 128, WuTiles<16>, (wu_tiles<Products, 128, 16, false>(p, s)));
TILED_ENTRY(sliced128_scan, 128, ScanTiles<8>, (scan_tiles<Products, 128, 8, false>(p, s)));
TILED_ENTRY(sliced128_output, 128, OutputNarrow, (output_tiles<Products, 128, 32, 16, false>(p, s)));
TILED_ENTRY(prefetch256_factors, 256, FactorTiles, (factor_tiles<Products, 256, true>(p, s)));
TILED_ENTRY(prefetch256_solve, 256, SolveTiles, (solve_tiles<Products, 256, true>(p, s)));
TILED_ENTRY(prefetch256_wu, 256, WuTiles<32>, (wu_tiles<Products, 256, 32, true>(p, s)));
TILED_ENTRY(prefetch256_scan, 256, ScanTiles<8>, (scan_tiles<Products, 256, 8, true>(p, s)));
TILED_ENTRY(prefetch256_output, 256, OutputWide, (output_tiles<Products, 256, 32, 32, true>(p, s)));

namespace {
using Split = Qw4GdnSplit;

// The ABI requires finite operands and intermediates. For finite f32, RNA
// rounds the discarded 13 bits away from zero at the midpoint; the sign bit
// stays unchanged, including subnormals and signed zero. This is the finite
// path of cvt.rna.tf32.f32 without its per-conversion NaN/Inf predicates.
__device__ float finite_tf32(float x) {
  return __uint_as_float((__float_as_uint(x) + 0x1000u) & 0xffffe000u);
}

template <int Products>
__device__ Split split(float x) {
  const float hi = finite_tf32(x);
  return {hi, Products == 3 ? finite_tf32(x - hi) : 0.0f};
}

__device__ Qw4GdnPrepared& prepared(const Qw4GdnPrefillParams& p, uint32_t c, uint32_t h) {
  auto* end = static_cast<Qw4GdnChunk*>(p.scratch) + uint64_t(p.sequences) * (p.tokens / C) * 32;
  return reinterpret_cast<Qw4GdnPrepared*>(end)[uint64_t(c) * 32 + h];
}

template <int Rows, int Stride>
struct SplitTile { float hi[Rows][Stride], lo[Rows][Stride]; };

template <int Products, int Rows, int Stride>
__device__ void stage_split(SplitTile<Rows, Stride>& tile, int r, int d, float x) {
  const auto v = split<Products>(x);
  tile.hi[r][d] = v.hi;
  tile.lo[r][d] = v.lo;
}

// Strides and depth are compile-time constants. Lane offsets are formed once;
// paired K groups use immediate load offsets, with no per-load swizzle.
// Separate hi/lo planes load directly into the MMA's contiguous register tuples.
// Interleaved pairs would require register moves to assemble every fragment.
template <int Products, int AR, int AK, int BK, int BC, int Depth>
__device__ void split_dot(float c[4], const float* ah, const float* al,
                         const float* bh, const float* bl) {
  const int group = (threadIdx.x % 32) / 4, lane = threadIdx.x % 4;
  const float* aph = ah + group * AR + lane * AK;
  const float* apl = al + group * AR + lane * AK;
  const float* bph = bh + lane * BK + group * BC;
  const float* bpl = bl + lane * BK + group * BC;
  #pragma unroll 2
  for (int k = 0; k < Depth; k += 8) {
    float a_hi[4], a_lo[4], b_hi[2], b_lo[2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int offset = (i % 2) * 8 * AR + (k + (i / 2) * 4) * AK;
      a_hi[i] = aph[offset];
      if constexpr (Products == 3) a_lo[i] = apl[offset];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int offset = (k + i * 4) * BK;
      b_hi[i] = bph[offset];
      if constexpr (Products == 3) b_lo[i] = bpl[offset];
    }
    if constexpr (Products == 3) {
      mma(c, a_lo, b_hi);
      mma(c, a_hi, b_lo);
    }
    mma(c, a_hi, b_hi);
  }
}

// Entry metadata fixes 256 threads. Bounding tid exposes fixed staging trip
// counts to the optimizer, including the absence of partial unroll remainders.
struct SplitFactors { SplitTile<C, 132> k; SplitTile<16, 132> q; float g[C], beta[C]; };

template <int Products>
__device__ void split_factors(const Qw4GdnPrefillParams& p, SplitFactors& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, m = (blockIdx.x % 4) * 16;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * D; x += 256)
    stage_split<Products>(s.k, x / D, x % D, p.k[(input_row(c, x / D) * 16 + h / 2) * D + x % D]);
  for (int x = tid; x < 16 * D; x += 256)
    stage_split<Products>(s.q, x / D, x % D, p.q[(input_row(c, m + x / D) * 16 + h / 2) * D + x % D]);
  if (tid < C) {
    s.g[tid] = p.log_decay[input_row(c, tid) * 32 + h];
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
  }
  __syncthreads();
  if (tid == 0) {
    float g = 0.0f;
    for (int r = 0; r < C; ++r) s.g[r] = g = g + s.g[r];
  }
  __syncthreads();
  if (m == 0 && tid < C) z.g[tid] = s.g[tid];
  const int n = warp * 8;
  float kk[4] = {}, qk[4] = {};
  split_dot<Products, 132, 1, 1, 132, D>(kk, &s.k.hi[m][0], &s.k.lo[m][0], &s.k.hi[n][0], &s.k.lo[n][0]);
  split_dot<Products, 132, 1, 1, 132, D>(qk, &s.q.hi[0][0], &s.q.lo[0][0], &s.k.hi[n][0], &s.k.lo[n][0]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = m + row(i), j = n + col(i);
    const float decay = j <= r ? expf(s.g[r] - s.g[j]) : 0.0f;
    z.w[r][j] = j < r ? (s.beta[r] * kk[i]) * decay : 0.0f;
    z.qk[r][j] = j <= r ? qk[i] * decay : 0.0f;
  }
}

struct SplitWu { SplitTile<C, 68> t; SplitTile<C, 40> b; float beta[C], gamma[C], decay[C]; };

template <int Products, bool Cached>
__device__ void split_wu(const Qw4GdnPrefillParams& p, SplitWu& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, slice = (blockIdx.x % 4) * 32;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  for (int x = tid; x < C * C; x += 256)
    stage_split<Products>(s.t, x / C, x % C, z.inverse[x / C][x % C]);
  if (tid < C) {
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
    s.gamma[tid] = expf(z.g[tid]);
    if constexpr (Cached) s.decay[tid] = expf(z.g[C - 1] - z.g[tid]);
  }
  __syncthreads();
  for (int which = 0; which < 2; ++which) {
    for (int x = tid; x < C * 32; x += 256) {
      const int r = x / 32, d = slice + x % 32;
      const uint64_t at = input_row(c, r);
      const float raw = which == 0 ? p.k[(at * 16 + h / 2) * D + d] : p.v[(at * 32 + h) * D + d];
      const float value = which == 0 ? (s.beta[r] * s.gamma[r]) * raw : s.beta[r] * raw;
      stage_split<Products>(s.b, r, x % 32, value);
      if constexpr (Cached) {
        if (which == 0) {
          const auto pair = split<Products>(s.decay[r] * raw);
          prepared(p, c, h).k[0][r][d] = pair.hi;
          prepared(p, c, h).k[1][r][d] = pair.lo;
        }
      }
    }
    __syncthreads();
    for (int tile = warp; tile < 16; tile += 8) {
      const int m = (tile / 4) * 16, n = (tile % 4) * 8;
      float v[4] = {};
      split_dot<Products, 68, 1, 40, 1, C>(v, &s.t.hi[m][0], &s.t.lo[m][0], &s.b.hi[0][n], &s.b.lo[0][n]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), d = slice + n + col(i);
        if (which == 0) {
          z.w[r][d] = v[i];
          if constexpr (Cached) {
            const auto pair = split<Products>(v[i]);
            prepared(p, c, h).w[0][r][d] = pair.hi;
            prepared(p, c, h).w[1][r][d] = pair.lo;
          }
        } else z.u[r][d] = v[i];
      }
    }
    __syncthreads();
  }
}

template <bool Cached>
struct SplitScan {
  float state[D][8];
  SplitTile<D, 16> s;
  SplitTile<C, 16> d;
  SplitTile<Cached ? 1 : C, 132> operand;
  float decay[C];
};

template <int Products, bool Cached>
__device__ void split_scan(const Qw4GdnPrefillParams& p, SplitScan<Cached>& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, slice = (blockIdx.x % 16) * 8;
  const uint32_t seq = blockIdx.x / 16, h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  for (int x = tid; x < D * 8; x += 256) {
    const float v = p.initial[state_at + (x / 8) * D + slice + x % 8];
    s.state[x / 8][x % 8] = v;
    stage_split<Products>(s.s, x / 8, x % 8, v);
  }
  __syncthreads();
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = chunk(p, c, h);
    const float gamma = expf(z.g[C - 1]);
    for (int x = tid; x < D * 8; x += 256)
      z.state[x / 8][slice + x % 8] = s.state[x / 8][x % 8];
    if constexpr (!Cached) {
      for (int x = tid; x < C * D; x += 256)
        stage_split<Products>(s.operand, x / D, x % D, z.w[x / D][x % D]);
      if (tid < C) s.decay[tid] = expf(z.g[C - 1] - z.g[tid]);
      __syncthreads();
    }
    if (warp < 4) {
      const int m = warp * 16;
      float v[4] = {};
      if constexpr (Cached)
        split_dot<Products, 128, 1, 16, 1, D>(v, &prepared(p, c, h).w[0][m][0], &prepared(p, c, h).w[1][m][0], &s.s.hi[0][0], &s.s.lo[0][0]);
      else
        split_dot<Products, 132, 1, 16, 1, D>(v, &s.operand.hi[m][0], &s.operand.lo[m][0], &s.s.hi[0][0], &s.s.lo[0][0]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = col(i);
        const float delta = z.u[r][slice + j] - v[i];
        z.delta[r][slice + j] = delta;
        stage_split<Products>(s.d, r, j, delta);
      }
    }
    // All WS readers finish before state is overwritten. The same barrier
    // publishes delta and releases the reusable operand allocation.
    __syncthreads();
    if constexpr (!Cached) {
      for (int x = tid; x < C * D; x += 256) {
        const int r = x / D, d = x % D;
        stage_split<Products>(s.operand, r, d, s.decay[r] * p.k[(input_row(c, r) * 16 + h / 2) * D + d]);
      }
      __syncthreads();
    }
    const int m = warp * 16;
    float v[4] = {};
    if constexpr (Cached)
      split_dot<Products, 1, 128, 16, 1, C>(v, &prepared(p, c, h).k[0][0][m], &prepared(p, c, h).k[1][0][m], &s.d.hi[0][0], &s.d.lo[0][0]);
    else
      split_dot<Products, 1, 132, 16, 1, C>(v, &s.operand.hi[0][m], &s.operand.lo[0][m], &s.d.hi[0][0], &s.d.lo[0][0]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = m + row(i), j = col(i);
      const float value = gamma * s.state[r][j] + v[i];
      s.state[r][j] = value;
      stage_split<Products>(s.s, r, j, value);
    }
    __syncthreads();
  }
  for (int x = tid; x < D * 8; x += 256)
    p.final_state[state_at + (x / 8) * D + slice + x % 8] = s.state[x / 8][x % 8];
}

struct SplitOutput { SplitTile<32, 132> a; SplitTile<D, 40> b; float gamma[32]; };

template <int Products>
__device__ void split_output(const Qw4GdnPrefillParams& p, SplitOutput& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32;
  const int m0 = ((blockIdx.x % 8) / 4) * 32, n0 = (blockIdx.x % 4) * 32;
  const uint32_t c = blockIdx.x / 8, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  if (tid < 32) s.gamma[tid] = expf(z.g[m0 + tid]);
  __syncthreads();
  for (int x = tid; x < 32 * D; x += 256)
    stage_split<Products>(s.a, x / D, x % D, s.gamma[x / D] * p.q[(input_row(c, m0 + x / D) * 16 + h / 2) * D + x % D]);
  for (int x = tid; x < D * 32; x += 256)
    stage_split<Products>(s.b, x / 32, x % 32, z.state[x / 32][n0 + x % 32]);
  __syncthreads();
  const int m = (warp / 4) * 16, n = (warp % 4) * 8;
  float inter[4] = {}, intra[4] = {};
  split_dot<Products, 132, 1, 40, 1, D>(inter, &s.a.hi[m][0], &s.a.lo[m][0], &s.b.hi[0][n], &s.b.lo[0][n]);
  __syncthreads();
  for (int x = tid; x < 32 * C; x += 256)
    stage_split<Products>(s.a, x / C, x % C, z.qk[m0 + x / C][x % C]);
  for (int x = tid; x < C * 32; x += 256)
    stage_split<Products>(s.b, x / 32, x % 32, z.delta[x / 32][n0 + x % 32]);
  __syncthreads();
  split_dot<Products, 132, 1, 40, 1, C>(intra, &s.a.hi[m][0], &s.a.lo[m][0], &s.b.hi[0][n], &s.b.lo[0][n]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint64_t at = (input_row(c, m0 + m + row(i)) * 32 + h) * D + n0 + n + col(i);
    const float v = inter[i] + intra[i];
    p.raw_output[at] = v;
    const uint32_t bits = __float_as_uint(v);
    p.output[at] = __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
  }
}
}  // namespace

static_assert(sizeof(SplitFactors) == 84992 && sizeof(SplitWu) == 56064);
static_assert(sizeof(SplitScan<false>) == 96512 && sizeof(SplitScan<true>) == 29984);
static_assert(sizeof(SplitOutput) == 74880);
TILED_ENTRY(presplit256_factors, 256, SplitFactors, (split_factors<Products>(p, s)));
TILED_ENTRY(presplit256_solve, 256, SolveTiles, (solve_tiles<Products, 256, true, true>(p, s)));
TILED_ENTRY(presplit256_wu, 256, SplitWu, (split_wu<Products, false>(p, s)));
TILED_ENTRY(presplit256_scan, 256, SplitScan<false>, (split_scan<Products, false>(p, s)));
TILED_ENTRY(presplit256_output, 256, SplitOutput, (split_output<Products>(p, s)));
TILED_ENTRY(cached256_wu, 256, SplitWu, (split_wu<Products, true>(p, s)));
TILED_ENTRY(cached256_scan, 256, SplitScan<true>, (split_scan<Products, true>(p, s)));
