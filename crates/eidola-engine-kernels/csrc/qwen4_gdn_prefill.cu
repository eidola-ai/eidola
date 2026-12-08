// Four-stage, absolute-64-position chunk forward. Factor and output grids
// parallelize across chunks; only the state scan follows the sequence chain.
// Explicit f32 operations and ordered K8 TF32 products define the default
// arithmetic. Separate BF16 entries use K16 products with f32 accumulation.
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

template <bool Packed>
__device__ auto& factor_chunk(const Qw4GdnPrefillParams& p, uint32_t c, uint32_t h) {
  if constexpr (Packed) return static_cast<Qw4GdnPackedChunk*>(p.scratch)[uint64_t(c) * 32 + h];
  else return chunk(p, c, h);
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

template <int Rows, int Stride, bool Expanded = true>
struct SplitTile {
  float data[Expanded ? 2 : 1][Rows][Stride];
  __device__ auto& hi() { return data[0]; }
  __device__ auto& lo() { return data[Expanded ? 1 : 0]; }
};

template <int Products, int Rows, int Stride, bool Expanded>
__device__ void stage_split(SplitTile<Rows, Stride, Expanded>& tile, int r, int d, float x) {
  if constexpr (Expanded) {
    const auto v = split<Products>(x);
    tile.hi()[r][d] = v.hi;
    tile.lo()[r][d] = v.lo;
  } else tile.hi()[r][d] = x;
}

__device__ float4 load_four(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}

__device__ float4 scale_four(float4 v, float scale) {
  return {scale * v.x, scale * v.y, scale * v.z, scale * v.w};
}

template <int Products>
__device__ void split_four(float4 v, float* hi, float* lo) {
  if constexpr (Products == 0) {
    const auto bf16 = [](float x) {
      const uint32_t bits = __float_as_uint(x);
      return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    };
    *reinterpret_cast<uint2*>(hi) = {bf16(v.x) | (bf16(v.y) << 16),
                                   bf16(v.z) | (bf16(v.w) << 16)};
  } else {
    const auto a = split<Products>(v.x), b = split<Products>(v.y);
    const auto c = split<Products>(v.z), d = split<Products>(v.w);
    *reinterpret_cast<float4*>(hi) = {a.hi, b.hi, c.hi, d.hi};
    *reinterpret_cast<float4*>(lo) = {a.lo, b.lo, c.lo, d.lo};
  }
}

template <int Products, int Rows, int Stride, bool Expanded>
__device__ void stage_four(SplitTile<Rows, Stride, Expanded>& tile, int r, int d, float4 v) {
  static_assert(Stride % 4 == 0);
  if constexpr (Expanded) split_four<Products>(v, &tile.hi()[r][d], &tile.lo()[r][d]);
  else *reinterpret_cast<float4*>(&tile.hi()[r][d]) = v;
}

// Strides and depth are compile-time constants. Lane offsets are formed once;
// paired K groups use immediate load offsets, with no per-load swizzle.
// Separate hi/lo planes load directly into the MMA's contiguous register tuples.
// Interleaved pairs would require register moves to assemble every fragment.
template <int Products, int AR, int AK, int BK, int BC, int Depth, bool RawA = false, bool RawB = false>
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
      if constexpr (RawA) {
        const auto v = split<Products>(aph[offset]);
        a_hi[i] = v.hi;
        a_lo[i] = v.lo;
      } else {
        a_hi[i] = aph[offset];
        if constexpr (Products == 3) a_lo[i] = apl[offset];
      }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int offset = (k + i * 4) * BK;
      if constexpr (RawB) {
        const auto v = split<Products>(bph[offset]);
        b_hi[i] = v.hi;
        b_lo[i] = v.lo;
      } else {
        b_hi[i] = bph[offset];
        if constexpr (Products == 3) b_lo[i] = bpl[offset];
      }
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
template <bool Expanded>
struct SplitFactorsT { SplitTile<C, 132, Expanded> k; SplitTile<16, 132, Expanded> q; float g[C], beta[C]; };

template <int Products, bool Expanded = true>
__device__ void split_factors(const Qw4GdnPrefillParams& p, SplitFactorsT<Expanded>& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, m = (blockIdx.x % 4) * 16;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  #pragma unroll
  for (int i = 0; i < C * D / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    stage_four<Products>(s.k, x / D, x % D, load_four(&p.k[(input_row(c, x / D) * 16 + h / 2) * D + x % D]));
  }
  #pragma unroll
  for (int i = 0; i < 16 * D / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    stage_four<Products>(s.q, x / D, x % D, load_four(&p.q[(input_row(c, m + x / D) * 16 + h / 2) * D + x % D]));
  }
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
  split_dot<Products, 132, 1, 1, 132, D, !Expanded, !Expanded>(kk, &s.k.hi()[m][0], &s.k.lo()[m][0], &s.k.hi()[n][0], &s.k.lo()[n][0]);
  split_dot<Products, 132, 1, 1, 132, D, !Expanded, !Expanded>(qk, &s.q.hi()[0][0], &s.q.lo()[0][0], &s.k.hi()[n][0], &s.k.lo()[n][0]);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = m + row(i), j = n + col(i);
    const float decay = j <= r ? expf(s.g[r] - s.g[j]) : 0.0f;
    z.w[r][j] = j < r ? (s.beta[r] * kk[i]) * decay : 0.0f;
    z.qk[r][j] = j <= r ? qk[i] * decay : 0.0f;
  }
}

template <bool Expanded>
struct SplitWuT { SplitTile<C, 68, Expanded> t; SplitTile<C, 40, Expanded> b; float beta[C], gamma[C], decay[C]; };

template <int Products, bool Cached, bool Expanded = true>
__device__ void split_wu(const Qw4GdnPrefillParams& p, SplitWuT<Expanded>& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, slice = (blockIdx.x % 4) * 32;
  const uint32_t c = blockIdx.x / 4, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  #pragma unroll
  for (int i = 0; i < C * C / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    stage_four<Products>(s.t, x / C, x % C, load_four(&z.inverse[x / C][x % C]));
  }
  if (tid < C) {
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
    s.gamma[tid] = expf(z.g[tid]);
    if constexpr (Cached) s.decay[tid] = expf(z.g[C - 1] - z.g[tid]);
  }
  __syncthreads();
  for (int which = 0; which < 2; ++which) {
    #pragma unroll
    for (int i = 0; i < C * 32 / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      const int r = x / 32, d = slice + x % 32;
      const uint64_t at = input_row(c, r);
      const float4 raw = load_four(which == 0 ? &p.k[(at * 16 + h / 2) * D + d] : &p.v[(at * 32 + h) * D + d]);
      const float scale = which == 0 ? s.beta[r] * s.gamma[r] : s.beta[r];
      stage_four<Products>(s.b, r, x % 32, scale_four(raw, scale));
      if constexpr (Cached) {
        if (which == 0) {
          split_four<Products>(scale_four(raw, s.decay[r]), &prepared(p, c, h).k[0][r][d], &prepared(p, c, h).k[1][r][d]);
        }
      }
    }
    __syncthreads();
    for (int tile = warp; tile < 16; tile += 8) {
      const int m = (tile / 4) * 16, n = (tile % 4) * 8;
      float v[4] = {};
      split_dot<Products, 68, 1, 40, 1, C, !Expanded, !Expanded>(v, &s.t.hi()[m][0], &s.t.lo()[m][0], &s.b.hi()[0][n], &s.b.lo()[0][n]);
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

template <bool Cached, bool Expanded = true, int Width = 8>
struct SplitScan {
  float state[D][Width];
  SplitTile<D, Width, Expanded> s;
  SplitTile<C, Width, Expanded> d;
  SplitTile<Cached ? 1 : C, 132, Expanded> operand;
  float decay[C];
};

template <int Products, bool Cached, bool Expanded = true, int Width = 8>
__device__ void split_scan(const Qw4GdnPrefillParams& p, SplitScan<Cached, Expanded, Width>& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32, slice = (blockIdx.x % (D / Width)) * Width;
  const uint32_t seq = blockIdx.x / (D / Width), h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  for (int x = tid; x < D * Width; x += 256) {
    const float v = p.initial[state_at + (x / Width) * D + slice + x % Width];
    s.state[x / Width][x % Width] = v;
    stage_split<Products>(s.s, x / Width, x % Width, v);
  }
  __syncthreads();
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = chunk(p, c, h);
    const float gamma = expf(z.g[C - 1]);
    for (int x = tid; x < D * Width; x += 256)
      z.state[x / Width][slice + x % Width] = s.state[x / Width][x % Width];
    if constexpr (!Cached) {
      #pragma unroll
      for (int i = 0; i < C * D / 1024; ++i) {
        const int x = tid * 4 + i * 1024;
        stage_four<Products>(s.operand, x / D, x % D, load_four(&z.w[x / D][x % D]));
      }
      if (tid < C) s.decay[tid] = expf(z.g[C - 1] - z.g[tid]);
      __syncthreads();
    }
    for (int tile = warp; tile < 4 * (Width / 8); tile += 8) {
      const int m = (tile / (Width / 8)) * 16, n = (tile % (Width / 8)) * 8;
      float v[4] = {};
      if constexpr (Cached)
        split_dot<Products, 128, 1, Width, 1, D, false, !Expanded>(v, &prepared(p, c, h).w[0][m][0], &prepared(p, c, h).w[1][m][0], &s.s.hi()[0][n], &s.s.lo()[0][n]);
      else
        split_dot<Products, 132, 1, Width, 1, D, !Expanded, !Expanded>(v, &s.operand.hi()[m][0], &s.operand.lo()[m][0], &s.s.hi()[0][n], &s.s.lo()[0][n]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        const float delta = z.u[r][slice + j] - v[i];
        z.delta[r][slice + j] = delta;
        stage_split<Products>(s.d, r, j, delta);
      }
    }
    // All WS readers finish before state is overwritten. The same barrier
    // publishes delta and releases the reusable operand allocation.
    __syncthreads();
    if constexpr (!Cached) {
      #pragma unroll
      for (int i = 0; i < C * D / 1024; ++i) {
        const int x = tid * 4 + i * 1024;
        const int r = x / D, d = x % D;
        stage_four<Products>(s.operand, r, d, scale_four(load_four(&p.k[(input_row(c, r) * 16 + h / 2) * D + d]), s.decay[r]));
      }
      __syncthreads();
    }
    for (int tile = warp; tile < 8 * (Width / 8); tile += 8) {
      const int m = (tile / (Width / 8)) * 16, n = (tile % (Width / 8)) * 8;
      float v[4] = {};
      if constexpr (Cached)
        split_dot<Products, 1, 128, Width, 1, C, false, !Expanded>(v, &prepared(p, c, h).k[0][0][m], &prepared(p, c, h).k[1][0][m], &s.d.hi()[0][n], &s.d.lo()[0][n]);
      else
        split_dot<Products, 1, 132, Width, 1, C, !Expanded, !Expanded>(v, &s.operand.hi()[0][m], &s.operand.lo()[0][m], &s.d.hi()[0][n], &s.d.lo()[0][n]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = m + row(i), j = n + col(i);
        const float value = gamma * s.state[r][j] + v[i];
        s.state[r][j] = value;
        stage_split<Products>(s.s, r, j, value);
      }
    }
    __syncthreads();
  }
  for (int x = tid; x < D * Width; x += 256)
    p.final_state[state_at + (x / Width) * D + slice + x % Width] = s.state[x / Width][x % Width];
}

template <bool Expanded>
struct SplitOutputT { SplitTile<32, 132, Expanded> a; SplitTile<D, 40, Expanded> b; float gamma[32]; };

template <int Products, bool Expanded = true>
__device__ void split_output(const Qw4GdnPrefillParams& p, SplitOutputT<Expanded>& s) {
  const int tid = threadIdx.x & 255, warp = tid / 32;
  const int m0 = ((blockIdx.x % 8) / 4) * 32, n0 = (blockIdx.x % 4) * 32;
  const uint32_t c = blockIdx.x / 8, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  if (tid < 32) s.gamma[tid] = expf(z.g[m0 + tid]);
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 32 * D / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    stage_four<Products>(s.a, x / D, x % D, scale_four(load_four(&p.q[(input_row(c, m0 + x / D) * 16 + h / 2) * D + x % D]), s.gamma[x / D]));
    stage_four<Products>(s.b, x / 32, x % 32, load_four(&z.state[x / 32][n0 + x % 32]));
  }
  __syncthreads();
  const int m = (warp / 4) * 16, n = (warp % 4) * 8;
  float inter[4] = {}, intra[4] = {};
  split_dot<Products, 132, 1, 40, 1, D, !Expanded, !Expanded>(inter, &s.a.hi()[m][0], &s.a.lo()[m][0], &s.b.hi()[0][n], &s.b.lo()[0][n]);
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < 32 * C / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    stage_four<Products>(s.a, x / C, x % C, load_four(&z.qk[m0 + x / C][x % C]));
    stage_four<Products>(s.b, x / 32, x % 32, load_four(&z.delta[x / 32][n0 + x % 32]));
  }
  __syncthreads();
  split_dot<Products, 132, 1, 40, 1, C, !Expanded, !Expanded>(intra, &s.a.hi()[m][0], &s.a.lo()[m][0], &s.b.hi()[0][n], &s.b.lo()[0][n]);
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

using SplitFactors = SplitFactorsT<true>;
using SplitWu = SplitWuT<true>;
using SplitOutput = SplitOutputT<true>;
using CompactFactors = SplitFactorsT<false>;
using CompactWu = SplitWuT<false>;
using CompactScan = SplitScan<false, false, 16>;
using CompactOutput = SplitOutputT<false>;
static_assert(sizeof(CompactFactors) == 42752 && sizeof(CompactWu) == 28416);
static_assert(sizeof(CompactScan) == 54528 && sizeof(CompactOutput) == 37504);
static_assert(sizeof(SplitFactors) == 84992 && sizeof(SplitWu) == 56064);
static_assert(sizeof(SplitScan<false>) == 84224 && sizeof(SplitScan<true>) == 17696);
static_assert(sizeof(SplitOutput) == 74880);
TILED_ENTRY(presplit256_factors, 256, SplitFactors, (split_factors<Products>(p, s)));
TILED_ENTRY(presplit256_solve, 256, SolveTiles, (solve_tiles<Products, 256, true, true>(p, s)));
TILED_ENTRY(presplit256_wu, 256, SplitWu, (split_wu<Products, false>(p, s)));
TILED_ENTRY(presplit256_scan, 256, SplitScan<false>, (split_scan<Products, false>(p, s)));
TILED_ENTRY(presplit256_output, 256, SplitOutput, (split_output<Products>(p, s)));
TILED_ENTRY(cached256_wu, 256, SplitWu, (split_wu<Products, true>(p, s)));
TILED_ENTRY(cached256_scan, 256, SplitScan<true>, (split_scan<Products, true>(p, s)));
TILED_ENTRY(compact256_factors, 256, CompactFactors, (split_factors<Products, false>(p, s)));
TILED_ENTRY(compact256_wu, 256, CompactWu, (split_wu<Products, false, false>(p, s)));
TILED_ENTRY(compact256_scan, 256, CompactScan, (split_scan<Products, false, false, 16>(p, s)));
TILED_ENTRY(compact256_output, 256, CompactOutput, (split_output<Products, false>(p, s)));

namespace {
// UMMA uses K-major SW128 operands, with 8 rows by 32 words per atom.
// Every plane begins at a 1024-byte boundary. TF32 uses one word per operand;
// the separate BF16 diagnostic packs two operands per word. TF32 keeps the
// baseline's ascending K8 low*high, high*low, high*high instruction sequence.
template <int Rows>
__device__ int umma_k_offset(int r, int k) {
  const int x = (k / 32) * Rows * 32 + (r / 8) * 256 + (r % 8) * 32 + k % 32;
  return x ^ ((x >> 3) & 28);
}

// Products zero is the separate BF16 operand experiment; state stays f32.
template <int Products, int Rows>
__device__ int umma_operand_offset(int r, int k) {
  return umma_k_offset<Rows>(r, Products == 0 ? k / 2 : k);
}

__device__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ void copy_four(float* destination, const float* source) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      :: "r"(shared_address(destination)), "l"(source) : "memory");
}

__device__ uint64_t umma_descriptor(const float* p, int leading, int stride) {
  return uint64_t((shared_address(p) >> 4) & 0x3fffu) | (uint64_t(leading) << 16)
      | (uint64_t(stride) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

__device__ void umma_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

template <bool Broadcast = true>
__device__ void umma_wait(uint64_t& bar, int phase) {
  if (!Broadcast || threadIdx.x < 32) {
    asm volatile("{ .reg .pred ready; wait_loop: "
        "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; "
        "@!ready bra wait_loop; }" :: "r"(shared_address(&bar)), "r"(phase) : "memory");
  }
  if constexpr (Broadcast) umma_sync();
  else asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ bool umma_elected() {
  uint32_t elected = 0;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mov.b32 %0, 1; }"
      : "+r"(elected));
  return elected != 0;
}

template <int Products, int M, int N>
__device__ void umma_mma(uint32_t dst, uint64_t a, uint64_t b, bool accumulate) {
  constexpr uint32_t format = Products == 0 ? 1u : 2u;
  constexpr uint32_t descriptor = (1u << 4) | (format << 7) | (format << 10)
      | (uint32_t(N / 8) << 17) | (uint32_t(M / 16) << 24);
  if constexpr (Products == 0) {
    if (umma_elected()) asm volatile("{ .reg .pred use_c; setp.ne.u32 use_c, %4, 0; "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, use_c; }"
        :: "r"(dst), "l"(a), "l"(b), "r"(descriptor), "r"(uint32_t(accumulate)), "r"(0u) : "memory");
  } else {
    if (umma_elected()) asm volatile("{ .reg .pred use_c; setp.ne.u32 use_c, %4, 0; "
        "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, {%5,%5,%5,%5}, use_c; }"
        :: "r"(dst), "l"(a), "l"(b), "r"(descriptor), "r"(uint32_t(accumulate)), "r"(0u) : "memory");
  }
}

template <int Products, int M, int N, int Depth, bool Commit = true>
__device__ void umma_dot(uint32_t dst, float* ah, float* al, float* bh, float* bl, uint64_t& bar, bool accumulate = false) {
  if (threadIdx.x < 32) {
    const uint64_t dah = umma_descriptor(ah, 1, 64), dal = umma_descriptor(al, 1, 64);
    const uint64_t dbh = umma_descriptor(bh, 1, 64), dbl = umma_descriptor(bl, 1, 64);
    #pragma unroll
    for (int k = 0; k < Depth; k += (Products == 0 ? 16 : 8)) {
      const int a = umma_operand_offset<Products, M>(0, k) / 4, b = umma_operand_offset<Products, N>(0, k) / 4;
      const uint64_t da = dah + a, db = dbh + b;
      if constexpr (Products == 3) {
        umma_mma<Products, M, N>(dst, dal + a, db, accumulate || k != 0);
        umma_mma<Products, M, N>(dst, da, dbl + b, true);
      }
      umma_mma<Products, M, N>(dst, da, db, Products == 3 || accumulate || k != 0);
    }
    if (Commit && umma_elected()) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
        :: "r"(shared_address(&bar)) : "memory");
  }
}

// M64 occupies the lower 16 lanes of each 32-lane TMEM row group; M128
// occupies every lane. Epilogues distribute columns across four or eight warps.
__device__ void umma_load8(uint32_t address, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
        "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ void umma_load16(uint32_t address, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
        "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
        "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
        "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

constexpr int OutputDepth = 64, OutputWidth = 128;
template <int Precision = 3>
struct UmmaOutput {
  static constexpr int Width = Precision == 0 ? 64 : OutputWidth;
  union {
    struct {
      alignas(1024) float a[Precision == 0 ? 1 : 2][C * OutputDepth / (Precision == 0 ? 2 : 1)],
          b[Precision == 0 ? 1 : 2][Width * OutputDepth / (Precision == 0 ? 2 : 1)];
    };
    float result[C][Width + 4];
  };
  float gamma[C];
  alignas(16) uint64_t bar;
  uint32_t tmem;
};

__device__ void umma_init(uint64_t& bar, uint32_t& tmem, int columns) {
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
        :: "r"(shared_address(&tmem)), "r"(columns) : "memory");
    // The allocation stays live; releasing the permit lets other CTAs allocate.
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared_address(&bar)) : "memory");
  }
  umma_sync();
}

__device__ void umma_free(uint32_t tmem, int columns) {
  umma_sync();
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
        :: "r"(tmem), "r"(columns) : "memory");
  }
}

template <int Products>
__device__ void umma_output(const Qw4GdnPrefillParams& p, UmmaOutput<(Products == 0 ? 0 : 3)>& s) {
  constexpr int Width = UmmaOutput<(Products == 0 ? 0 : 3)>::Width;
  // BF16 can accumulate both terms directly. TF32 preserves the separate
  // inter/intra rounding points and the final f32 addition.
  constexpr int Accumulators = Products == 0 ? 1 : 2;
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % (D / Width)) * Width;
  const uint32_t c = blockIdx.x / (D / Width), h = blockIdx.y;
  auto& z = chunk(p, c, h);
  umma_init(s.bar, s.tmem, Accumulators * Width);
  if (tid < C) s.gamma[tid] = expf(z.g[tid]);
  __syncthreads();
  int phase = 0;
  for (int which = 0; which < 2; ++which) {
    const int depth = which == 0 ? D : C;
    for (int k0 = 0; k0 < depth; k0 += OutputDepth) {
      #pragma unroll
      for (int i = 0; i < C * OutputDepth / 1024; ++i) {
        const int x = tid * 4 + i * 1024;
        const int r = x / OutputDepth, k = x % OutputDepth;
        const auto a = which == 0
            ? scale_four(load_four(&p.q[(input_row(c, r) * 16 + h / 2) * D + k0 + k]), s.gamma[r])
            : load_four(&z.qk[r][k0 + k]);
        const int at = umma_operand_offset<Products, C>(r, k);
        split_four<Products>(a, s.a[0] + at, s.a[Products == 0 ? 0 : 1] + at);
      }
      #pragma unroll
      for (int i = 0; i < OutputDepth / ((256 / Width) * 4); ++i) {
        const int n = tid % Width, k = (tid / Width) * 4 + i * ((256 / Width) * 4);
        const float* b = which == 0 ? &z.state[k0 + k][n0 + n] : &z.delta[k0 + k][n0 + n];
        const float4 raw = {b[0], b[D], b[2 * D], b[3 * D]};
        const int bt = umma_operand_offset<Products, Width>(n, k);
        split_four<Products>(raw, s.b[0] + bt, s.b[Products == 0 ? 0 : 1] + bt);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, Width, OutputDepth>(s.tmem + (Products == 0 ? 0 : which * Width),
          s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0 || (Products == 0 && which == 1));
      umma_wait(s.bar, phase);
      phase ^= 1;
    }
  }
  {
    const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
    for (int tile = 0; tile < Width / 32; ++tile) {
      const int n = tile * 32 + (tid / 128) * 16;
      float inter[16], intra[16];
      umma_load16(s.tmem + lane + n, inter);
      if constexpr (Products != 0) umma_load16(s.tmem + lane + Width + n, intra);
      if (tid % 32 < 16) {
        const int r = ((tid % 128) / 32) * 16 + tid % 32;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if constexpr (Products == 0) s.result[r][n + j] = inter[j];
          else s.result[r][n + j] = inter[j] + intra[j];
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < C * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / Width, n = x % Width;
    const float4 raw = load_four(&s.result[r][n]);
    const uint64_t at = (input_row(c, r) * 32 + h) * D + n0 + n;
    *reinterpret_cast<float4*>(p.raw_output + at) = raw;
    const auto rounded = [](float v) {
      const uint32_t bits = __float_as_uint(v);
      return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    };
    *reinterpret_cast<float4*>(p.output + at) = {rounded(raw.x), rounded(raw.y), rounded(raw.z), rounded(raw.w)};
  }
  umma_free(s.tmem, Accumulators * Width);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_output(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaOutput<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_output<3>(p, s); else umma_output<1>(p, s);
}
static_assert(sizeof(UmmaOutput<>) + 1024 == 100352);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_output, 256, 1, 1, sizeof(UmmaOutput<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

namespace {
// Adjacent inverse columns share A loads; each column retains its ascending FMA chain.
template <int PerWarp, bool Absolute = false, int Stride>
__device__ void invert_columns(float (&tile)[C][Stride], int first) {
  const int tid = threadIdx.x & 255, lane = tid % 32;
  const int column = first + (tid / 32) * PerWarp;
  float lo[PerWarp], hi[PerWarp];
  #pragma unroll
  for (int c = 0; c < PerWarp; ++c) {
    lo[c] = lane > column + c ? -tile[column + c][lane] : (lane == column + c ? 1.0f : 0.0f);
    hi[c] = lane + 32 > column + c ? -tile[column + c][lane + 32] : (lane + 32 == column + c ? 1.0f : 0.0f);
  }
  #pragma unroll 2
  for (int j = column + 1; j < 32; ++j) {
    const float a = -tile[j][lane], b = -tile[j][lane + 32];
    #pragma unroll
    for (int c = 0; c < PerWarp; ++c) {
      const float solved = __shfl_sync(0xffffffffu, lo[c], j);
      asm volatile("{ .reg .pred row_ok, col_ok, active; "
          "setp.gt.s32 row_ok, %3, %4; setp.gt.s32 col_ok, %4, %5; "
          "and.pred active, row_ok, col_ok; @active fma.rn.f32 %0, %1, %2, %0; }"
          : "+f"(lo[c]) : "f"(a), "f"(solved), "r"(lane), "r"(j), "r"(column + c));
      asm volatile("{ .reg .pred active; setp.gt.s32 active, %3, %4; "
          "@active fma.rn.f32 %0, %1, %2, %0; }"
          : "+f"(hi[c]) : "f"(b), "f"(solved), "r"(j), "r"(column + c));
    }
  }
  #pragma unroll 2
  for (int j = column < 32 ? 32 : column + 1; j < C - 1; ++j) {
    const float a = -tile[j][lane + 32];
    #pragma unroll
    for (int c = 0; c < PerWarp; ++c) {
      const float solved = __shfl_sync(0xffffffffu, hi[c], j - 32);
      asm volatile("{ .reg .pred row_ok, col_ok, active; "
          "setp.gt.s32 row_ok, %3, %4; setp.gt.s32 col_ok, %4, %5; "
          "and.pred active, row_ok, col_ok; @active fma.rn.f32 %0, %1, %2, %0; }"
          : "+f"(hi[c]) : "f"(a), "f"(solved), "r"(lane + 32), "r"(j), "r"(column + c));
    }
  }
  __syncthreads();
  #pragma unroll
  for (int c = 0; c < PerWarp; ++c) {
    tile[lane][(Absolute ? first : 0) + (tid / 32) * PerWarp + c] = lo[c];
    tile[lane + 32][(Absolute ? first : 0) + (tid / 32) * PerWarp + c] = hi[c];
  }
  __syncthreads();
}

constexpr int FactorDepth = 32;
template <int Precision = 3>
struct UmmaFactors {
  union {
    alignas(1024) float operands[Precision == 0 ? 2 : 4][C * FactorDepth];
    float result[2][C][68];
  };
  float g[C], beta[C];
  alignas(16) uint64_t bar;
  uint32_t tmem;
};

template <int Products, bool Packed = false>
__device__ void umma_factors(const Qw4GdnPrefillParams& p, UmmaFactors<(Products == 0 ? 0 : 3)>& s) {
  const int tid = threadIdx.x & 255;
  const uint32_t c = blockIdx.x, h = blockIdx.y;
  auto& z = factor_chunk<Packed>(p, c, h);
  umma_init(s.bar, s.tmem, 128);
  if (tid < C) {
    const uint64_t at = input_row(c, tid) * 32 + h;
    s.g[tid] = p.log_decay[at];
    s.beta[tid] = p.beta[at];
  }
  __syncthreads();
  if (tid == 0) {
    float g = 0.0f;
    for (int r = 0; r < C; ++r) s.g[r] = g = g + s.g[r];
  }
  __syncthreads();
  if (tid < C) z.g[tid] = s.g[tid];
  int phase = 0;
  for (int k0 = 0; k0 < D; k0 += FactorDepth) {
    float4 keys[C * FactorDepth / 1024], queries[C * FactorDepth / 1024];
    #pragma unroll
    for (int i = 0; i < C * FactorDepth / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / FactorDepth, k = x % FactorDepth;
      const uint64_t at = (input_row(c, r) * 16 + h / 2) * D + k0 + k;
      keys[i] = load_four(p.k + at);
      queries[i] = load_four(p.q + at);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C * FactorDepth / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / FactorDepth, k = x % FactorDepth;
      const int d = umma_operand_offset<Products, C>(r, k);
      split_four<Products>(keys[i], s.operands[0] + d, s.operands[Products == 0 ? 0 : 1] + d);
      split_four<Products>(queries[i], s.operands[Products == 0 ? 1 : 2] + d, s.operands[Products == 0 ? 1 : 3] + d);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    umma_sync();
    umma_dot<Products, 64, 64, FactorDepth, false>(s.tmem,
        s.operands[0], s.operands[Products == 0 ? 0 : 1], s.operands[0], s.operands[Products == 0 ? 0 : 1], s.bar, k0 != 0);
    umma_dot<Products, 64, 64, FactorDepth>(s.tmem + 64,
        s.operands[Products == 0 ? 1 : 2], s.operands[Products == 0 ? 1 : 3], s.operands[0], s.operands[Products == 0 ? 0 : 1], s.bar, k0 != 0);
    umma_wait<false>(s.bar, phase);
    phase ^= 1;
  }
  {
    const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
    for (int n = (tid / 128) * 8; n < C; n += 16) {
      float kk[8], qk[8];
      umma_load8(s.tmem + lane + n, kk);
      umma_load8(s.tmem + lane + 64 + n, qk);
      if (tid % 32 < 16) {
        const int r = ((tid % 128) / 32) * 16 + tid % 32;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int j = n + i;
          const float decay = j <= r ? expf(s.g[r] - s.g[j]) : 0.0f;
          s.result[0][j][r] = j < r ? (s.beta[r] * kk[i]) * decay : 0.0f;
          s.result[1][r][j] = j <= r ? qk[i] * decay : 0.0f;
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < C * C / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / C, j = x % C;
    *reinterpret_cast<float4*>(&z.qk[r][j]) = load_four(&s.result[1][r][j]);
  }
  umma_free(s.tmem, 128);
  invert_columns<4, true>(s.result[0], 0);
  invert_columns<4, true>(s.result[0], 32);
  #pragma unroll
  for (int i = 0; i < C * C / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / C, j = x % C;
    *reinterpret_cast<float4*>(&z.inverse[r][j]) = load_four(&s.result[0][r][j]);
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_factors(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaFactors<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_factors<3>(p, s); else umma_factors<1>(p, s);
}
static_assert(sizeof(UmmaFactors<>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_factors, 256, 1, 1, sizeof(UmmaFactors<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

namespace {
template <int Width, int WsDepth, int UpdateDepth, int Precision = 3>
struct UmmaScan {
  static constexpr int ASize = C * WsDepth > D * UpdateDepth ? C * WsDepth : D * UpdateDepth;
  static constexpr int BDepth = WsDepth > UpdateDepth ? WsDepth : UpdateDepth;
  alignas(1024) float a[Precision == 0 ? 1 : 2][ASize / (Precision == 0 ? 2 : 1)],
      b[Precision == 0 ? 1 : 2][Width * BDepth / (Precision == 0 ? 2 : 1)];
  float state[D][Width + 4], delta[C][Width + 4], decay[C];
  alignas(16) uint64_t bar;
  uint32_t tmem;
};

template <int Products = 3, bool Raw = false, bool Packed = false>
__device__ auto& umma_prepared(const Qw4GdnPrefillParams& p, uint32_t c, uint32_t h) {
  auto* end = static_cast<unsigned char*>(p.scratch) + uint64_t(p.sequences) * (p.tokens / C) * 32
      * (Packed ? sizeof(Qw4GdnPackedChunk) : sizeof(Qw4GdnChunk));
  if constexpr (Raw) return reinterpret_cast<Qw4GdnRawPrepared*>(end)[uint64_t(c) * 32 + h];
  else if constexpr (Products == 0) return reinterpret_cast<Qw4GdnBf16Prepared*>(end)[uint64_t(c) * 32 + h];
  else return reinterpret_cast<Qw4GdnPrepared*>(end)[uint64_t(c) * 32 + h];
}

template <int Products, int Width, int WsDepth, int UpdateDepth, bool Cached = false>
__device__ void umma_scan(const Qw4GdnPrefillParams& p, UmmaScan<Width, WsDepth, UpdateDepth, (Products == 0 ? 0 : 3)>& s) {
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % (D / Width)) * Width;
  const uint32_t seq = blockIdx.x / (D / Width), h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  umma_init(s.bar, s.tmem, 32);
  #pragma unroll
  for (int i = 0; i < D * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / Width, n = x % Width;
    *reinterpret_cast<float4*>(&s.state[r][n]) = load_four(p.initial + state_at + r * D + n0 + n);
  }
  __syncthreads();
  int phase = 0;
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = chunk(p, c, h);
    const float gamma = expf(z.g[C - 1]);
    if (!Cached && tid < C) {
      s.decay[tid] = expf(z.g[C - 1] - z.g[tid]);
    }

    #pragma unroll
    for (int i = 0; i < D * Width / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / Width, n = x % Width;
      *reinterpret_cast<float4*>(&z.state[r][n0 + n]) = load_four(&s.state[r][n]);
    }

    for (int k0 = 0; k0 < D; k0 += WsDepth) {
      if constexpr (Cached) {
        static_assert(Products == 0 && WsDepth == D);
        const float* source = &umma_prepared<Products>(p, c, h).w[0][0][0];
        for (int x = tid * 4; x < C * D / 2; x += 1024) copy_four(s.a[0] + x, source + x);
        for (int x = tid * 4; x < C * Width; x += 1024)
          *reinterpret_cast<float4*>(&s.delta[x / Width][x % Width]) = load_four(&z.u[x / Width][n0 + x % Width]);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
      } else {
        float4 pending[C * WsDepth / 1024];
        #pragma unroll
        for (int i = 0; i < C * WsDepth / 1024; ++i) {
          const int x = tid * 4 + i * 1024, r = x / WsDepth, k = x % WsDepth;
          pending[i] = load_four(&z.w[r][k0 + k]);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < C * WsDepth / 1024; ++i) {
          const int x = tid * 4 + i * 1024, r = x / WsDepth, k = x % WsDepth;
          const int at = umma_operand_offset<Products, C>(r, k);
          split_four<Products>(pending[i], s.a[0] + at, s.a[Products == 0 ? 0 : 1] + at);
        }
      }

      for (int k = (tid / Width) * 4; k < WsDepth; k += (256 / Width) * 4) {
        const int n = tid % Width;
        const float4 raw = {s.state[k0 + k][n], s.state[k0 + k + 1][n],
                            s.state[k0 + k + 2][n], s.state[k0 + k + 3][n]};
        const int bt = umma_operand_offset<Products, Width>(n, k);
        split_four<Products>(raw, s.b[0] + bt, s.b[Products == 0 ? 0 : 1] + bt);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, Width, WsDepth>(s.tmem, s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0);
      umma_wait<false>(s.bar, phase);
      phase ^= 1;
    }
    if (tid < 128) {
      const uint32_t lane = uint32_t((tid / 32) * 32) << 16;
      for (int n = 0; n < Width; n += 8) {
        float ws[8]; umma_load8(s.tmem + lane + n, ws);
        if (tid % 32 < 16) {
          const int r = (tid / 32) * 16 + tid % 32;
          const float* urow = Cached ? &s.delta[r][n] : &z.u[r][n0 + n];
          const auto lo = load_four(urow), hi = load_four(urow + 4);
          const float u[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) s.delta[r][n + j] = u[j] - ws[j];
        }
      }
    }
    umma_sync();

    for (int x = tid * 4; x < C * Width; x += 1024) {
      const int r = x / Width, n = x % Width;
      *reinterpret_cast<float4*>(&z.delta[r][n0 + n]) = load_four(&s.delta[r][n]);
    }

    for (int k0 = 0; k0 < C; k0 += UpdateDepth) {
      if constexpr (Cached) {
        static_assert(Products == 0 && UpdateDepth == C);
        const float* source = &umma_prepared<Products>(p, c, h).k[0][0][0];
        for (int x = tid * 4; x < C * D / 2; x += 1024) copy_four(s.a[0] + x, source + x);
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
      } else {
        float4 pending[UpdateDepth / 8];
        #pragma unroll
        for (int i = 0; i < UpdateDepth / 8; ++i) {
          const int d = tid % D, k = (tid / D) * 4 + i * 8;
          const float* key = &p.k[(input_row(c, k0 + k) * 16 + h / 2) * D + d];
          pending[i] = {key[0], key[16 * D], key[32 * D], key[48 * D]};
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < UpdateDepth / 8; ++i) {
          const int d = tid % D, k = (tid / D) * 4 + i * 8;
          const auto v = pending[i];
          const float4 raw = {s.decay[k0 + k] * v.x, s.decay[k0 + k + 1] * v.y,
                              s.decay[k0 + k + 2] * v.z, s.decay[k0 + k + 3] * v.w};
          const int at = umma_operand_offset<Products, D>(d, k);
          split_four<Products>(raw, s.a[0] + at, s.a[Products == 0 ? 0 : 1] + at);
        }
      }

      for (int k = (tid / Width) * 4; k < UpdateDepth; k += (256 / Width) * 4) {
        const int n = tid % Width;
        const float4 raw = {s.delta[k0 + k][n], s.delta[k0 + k + 1][n],
                            s.delta[k0 + k + 2][n], s.delta[k0 + k + 3][n]};
        const int bt = umma_operand_offset<Products, Width>(n, k);
        split_four<Products>(raw, s.b[0] + bt, s.b[Products == 0 ? 0 : 1] + bt);
      }

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 128, Width, UpdateDepth>(s.tmem, s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0);
      umma_wait<false>(s.bar, phase);
      phase ^= 1;
    }
    if (tid < 128) {
      const uint32_t lane = uint32_t((tid / 32) * 32) << 16;
      for (int n = 0; n < Width; n += 8) {
        float update[8]; umma_load8(s.tmem + lane + n, update);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s.state[tid][n + j] = gamma * s.state[tid][n + j] + update[j];
      }
    }
    umma_sync();
  }
  #pragma unroll
  for (int i = 0; i < D * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / Width, n = x % Width;
    *reinterpret_cast<float4*>(p.final_state + state_at + r * D + n0 + n) = load_four(&s.state[r][n]);
  }
  umma_free(s.tmem, 32);
}

template <int Products, int Width, bool Packed = false>
__device__ void umma_cached_pipeline(const Qw4GdnPrefillParams& p, UmmaScan<Width, 128, 64>& s) {
  constexpr int Tile = 4096, BTile = Width * 64;
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % (D / Width)) * Width;
  const uint32_t seq = blockIdx.x / (D / Width), h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  umma_init(s.bar, s.tmem, 32);
  #pragma unroll
  for (int i = 0; i < D * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    *reinterpret_cast<float4*>(&s.state[x / Width][x % Width]) =
        load_four(p.initial + state_at + (x / Width) * D + n0 + x % Width);
  }
  __syncthreads();
  const auto stage_a = [&](bool update, int buffer, uint32_t c, int part) {
    const auto& cache = umma_prepared<Products, false, Packed>(p, c, h);
    const float* hi = update ? &cache.k[0][0][0] : &cache.w[0][0][0];
    const float* lo = update ? &cache.k[1][0][0] : &cache.w[1][0][0];
    #pragma unroll
    for (int i = 0; i < Tile / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      copy_four(s.a[0] + buffer * Tile + x, hi + part * Tile + x);
      if constexpr (Products == 3) copy_four(s.a[1] + buffer * Tile + x, lo + part * Tile + x);
    }
  };
  const auto stage_b = [&](bool update, int buffer, int part) {
    const int depth = update ? 32 : 64;
    for (int k = (tid / Width) * 4; k < depth; k += (256 / Width) * 4) {
      const int n = tid % Width, row = part * depth + k;
      const float4 raw = update
          ? float4{s.delta[row][n], s.delta[row + 1][n], s.delta[row + 2][n], s.delta[row + 3][n]}
          : float4{s.state[row][n], s.state[row + 1][n], s.state[row + 2][n], s.state[row + 3][n]};
      const int at = buffer * BTile + umma_k_offset<Width>(n, k);
      split_four<Products>(raw, s.b[0] + at, s.b[1] + at);
    }
  };
  const auto finish_staging = [&]() {
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    umma_sync();
  };
  stage_a(false, 0, seq * nc, 0);
  int phase = 0;
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = factor_chunk<Packed>(p, c, h);
    #pragma unroll
    for (int i = 0; i < D * Width / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      *reinterpret_cast<float4*>(&z.state[x / Width][n0 + x % Width]) =
          load_four(&s.state[x / Width][x % Width]);
    }
    stage_b(false, 0, 0);
    finish_staging();
    umma_dot<Products, 64, Width, 64>(s.tmem, s.a[0], s.a[1], s.b[0], s.b[1], s.bar);
    stage_a(false, 1, c, 1);
    if (tid == 0) s.decay[0] = expf(z.g[C - 1]);
    for (int x = tid * 4; x < C * Width; x += 1024) {
      const int r = x / Width, n = x % Width;
      *reinterpret_cast<float4*>(&s.delta[r][n]) = load_four(&z.u[r][n0 + n]);
    }
    stage_b(false, 1, 1);
    finish_staging();
    umma_wait<false>(s.bar, phase);
    phase ^= 1;
    umma_dot<Products, 64, Width, 64>(s.tmem, s.a[0] + Tile, s.a[1] + Tile,
        s.b[0] + BTile, s.b[1] + BTile, s.bar, true);
    stage_a(true, 0, c, 0);
    umma_wait<false>(s.bar, phase);
    phase ^= 1;
    if (tid < 128) {
      const uint32_t lane = uint32_t((tid / 32) * 32) << 16;
      for (int n = 0; n < Width; n += 8) {
        float ws[8]; umma_load8(s.tmem + lane + n, ws);
        if (tid % 32 < 16) {
          const int r = (tid / 32) * 16 + tid % 32;
          const auto lo = load_four(&s.delta[r][n]), hi = load_four(&s.delta[r][n + 4]);
          const float u[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) s.delta[r][n + j] = u[j] - ws[j];
        }
      }
    }
    umma_sync();
    for (int x = tid * 4; x < C * Width; x += 1024) {
      *reinterpret_cast<float4*>(&z.delta[x / Width][n0 + x % Width]) =
          load_four(&s.delta[x / Width][x % Width]);
    }
    stage_b(true, 0, 0);
    finish_staging();
    umma_dot<Products, 128, Width, 32>(s.tmem, s.a[0], s.a[1], s.b[0], s.b[1], s.bar);
    stage_a(true, 1, c, 1);
    stage_b(true, 1, 1);
    finish_staging();
    umma_wait<false>(s.bar, phase);
    phase ^= 1;
    umma_dot<Products, 128, Width, 32>(s.tmem, s.a[0] + Tile, s.a[1] + Tile,
        s.b[0] + BTile, s.b[1] + BTile, s.bar, true);
    if (ci + 1 < nc) stage_a(false, 0, c + 1, 0);
    umma_wait<false>(s.bar, phase);
    phase ^= 1;
    if (tid < 128) {
      const uint32_t lane = uint32_t((tid / 32) * 32) << 16;
      for (int n = 0; n < Width; n += 8) {
        float update[8]; umma_load8(s.tmem + lane + n, update);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s.state[tid][n + j] = s.decay[0] * s.state[tid][n + j] + update[j];
      }
    }
    umma_sync();
  }
  #pragma unroll
  for (int i = 0; i < D * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024;
    *reinterpret_cast<float4*>(p.final_state + state_at + (x / Width) * D + n0 + x % Width) =
        load_four(&s.state[x / Width][x % Width]);
  }
  umma_free(s.tmem, 32);
}

}  // namespace
extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_scan(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaScan<16, 128, 64>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_scan<3, 16, 128, 64>(p, s); else umma_scan<1, 16, 128, 64>(p, s);
}
static_assert(sizeof(UmmaScan<16, 128, 64>) + 1024 == 99328);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_scan, 256, 1, 1, sizeof(UmmaScan<16, 128, 64>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_cached_scan(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaScan<16, 128, 64>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_cached_pipeline<3, 16>(p, s);
  else umma_cached_pipeline<1, 16>(p, s);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_cached_scan, 256, 1, 1, sizeof(UmmaScan<16, 128, 64>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

namespace {
constexpr int WuDepth = 32;
template <int Precision = 3>
struct UmmaWu {
  union {
    alignas(1024) float operands[Precision == 0 ? 2 : 4][C * WuDepth];
    float result[2][C][68];
  };
  float beta[C], bg[C];
  alignas(16) uint64_t bar;
  uint32_t tmem;
};

template <int Products, bool Cached = false>
__device__ void umma_wu(const Qw4GdnPrefillParams& p, UmmaWu<(Products == 0 ? 0 : 3)>& s) {
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % 2) * 64;
  const uint32_t c = blockIdx.x / 2, h = blockIdx.y;
  auto& z = chunk(p, c, h);
  umma_init(s.bar, s.tmem, 128);
  if (tid < C) {
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
    s.bg[tid] = s.beta[tid] * expf(z.g[tid]);
  }
  __syncthreads();
  int phase = 0;
  for (int k0 = 0; k0 < C; k0 += WuDepth) {
    #pragma unroll
    for (int i = 0; i < C * WuDepth / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / WuDepth, k = x % WuDepth;
      const int at = umma_operand_offset<Products, C>(r, k);
      split_four<Products>(load_four(&z.inverse[r][k0 + k]), s.operands[0] + at, s.operands[Products == 0 ? 0 : 1] + at);
    }
    for (int which = 0; which < 2; ++which) {
      #pragma unroll
      for (int i = 0; i < WuDepth / 16; ++i) {
        const int n = tid % 64, k = (tid / 64) * 4 + i * 16;
        float4 raw;
        if (which == 0) {
          const float* key = &p.k[(input_row(c, k0 + k) * 16 + h / 2) * D + n0 + n];
          raw = {s.bg[k0 + k] * key[0], s.bg[k0 + k + 1] * key[16 * D],
                 s.bg[k0 + k + 2] * key[32 * D], s.bg[k0 + k + 3] * key[48 * D]};
        } else {
          const float* v = &p.v[(input_row(c, k0 + k) * 32 + h) * D + n0 + n];
          raw = {s.beta[k0 + k] * v[0], s.beta[k0 + k + 1] * v[32 * D],
                 s.beta[k0 + k + 2] * v[64 * D], s.beta[k0 + k + 3] * v[96 * D]};
        }
        const int bt = umma_operand_offset<Products, 64>(n, k);
        split_four<Products>(raw, s.operands[Products == 0 ? 1 : 2] + bt, s.operands[Products == 0 ? 1 : 3] + bt);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, 64, WuDepth>(s.tmem + which * 64,
          s.operands[0], s.operands[Products == 0 ? 0 : 1], s.operands[Products == 0 ? 1 : 2], s.operands[Products == 0 ? 1 : 3], s.bar, k0 != 0);
      umma_wait(s.bar, phase); phase ^= 1;
    }
  }
  if constexpr (Cached) {
    auto& cache = umma_prepared<Products>(p, c, h);
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      for (int tile = 0; tile < C / 16; ++tile) {
        const int n = tile * 16 + (tid / 128) * 8;
        float u[8]; umma_load8(s.tmem + lane + 64 + n, u);
        if (tid % 32 < 16) {
          const int r = ((tid % 128) / 32) * 16 + tid % 32;
          #pragma unroll
          for (int j = 0; j < 8; ++j) s.result[0][r][n + j] = u[j];
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C * C / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / C, n = x % C;
      *reinterpret_cast<float4*>(&z.u[r][n0 + n]) = load_four(&s.result[0][r][n]);
    }
    umma_sync();
    float* hi = &s.operands[0][0];
    float* lo = hi + C * C;
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      for (int tile = 0; tile < C / 16; ++tile) {
        const int n = tile * 16 + (tid / 128) * 8;
        float w[8]; umma_load8(s.tmem + lane + n, w);
        if (tid % 32 < 16) {
          const int r = ((tid % 128) / 32) * 16 + tid % 32;
          const int a = umma_operand_offset<Products, C>(r, n), b = umma_operand_offset<Products, C>(r, n + 4);
          split_four<Products>({w[0], w[1], w[2], w[3]}, hi + a, lo + a);
          split_four<Products>({w[4], w[5], w[6], w[7]}, hi + b, lo + b);
        }
      }
    }
    umma_free(s.tmem, 128);
    #pragma unroll
    for (int i = 0; i < C * C / (Products == 0 ? 2 : 1) / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      *reinterpret_cast<float4*>(&cache.w[0][0][0] + C * n0 / (Products == 0 ? 2 : 1) + x) = load_four(hi + x);
      if constexpr (Products != 0) *reinterpret_cast<float4*>(&cache.w[1][0][0] + C * n0 / (Products == 0 ? 2 : 1) + x) = load_four(lo + x);
    }
    if (tid < C) s.bg[tid] = expf(z.g[C - 1] - z.g[tid]);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C / 16; ++i) {
      const int n = tid % 64, k = (tid / 64) * 4 + i * 16;
      const float* key = &p.k[(input_row(c, k) * 16 + h / 2) * D + n0 + n];
      const float4 raw = {s.bg[k] * key[0], s.bg[k + 1] * key[16 * D],
                          s.bg[k + 2] * key[32 * D], s.bg[k + 3] * key[48 * D]};
      const int at = umma_operand_offset<Products, C>(n, k);
      split_four<Products>(raw, hi + at, lo + at);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C * C / (Products == 0 ? 2 : 1) / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      const int at = (x / (C * 32)) * D * 32 + n0 * 32 + x % (C * 32);
      *reinterpret_cast<float4*>(&cache.k[0][0][0] + at) = load_four(hi + x);
      if constexpr (Products != 0) *reinterpret_cast<float4*>(&cache.k[1][0][0] + at) = load_four(lo + x);
    }
  } else {
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      for (int tile = 0; tile < C / 16; ++tile) {
        const int n = tile * 16 + (tid / 128) * 8;
        float w[8], u[8];
        umma_load8(s.tmem + lane + n, w);
        umma_load8(s.tmem + lane + 64 + n, u);
        if (tid % 32 < 16) {
          const int r = ((tid % 128) / 32) * 16 + tid % 32;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            s.result[0][r][n + j] = w[j]; s.result[1][r][n + j] = u[j];
          }
        }
      }
    }
    umma_free(s.tmem, 128);
    #pragma unroll
    for (int i = 0; i < C * C / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / C, n = x % C;
      *reinterpret_cast<float4*>(&z.w[r][n0 + n]) = load_four(&s.result[0][r][n]);
      *reinterpret_cast<float4*>(&z.u[r][n0 + n]) = load_four(&s.result[1][r][n]);
    }
  }
}
}  // namespace
extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_wu(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaWu<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_wu<3>(p, s); else umma_wu<1>(p, s);
}
static_assert(sizeof(UmmaWu<>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_wu, 256, 1, 1, sizeof(UmmaWu<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_cached_wu(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaWu<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_wu<3, true>(p, s); else umma_wu<1, true>(p, s);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_cached_wu, 256, 1, 1, sizeof(UmmaWu<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

namespace {
__device__ void solve_grouped(const Qw4GdnPrefillParams& p, SolveTiles& s) {
  constexpr int Columns = 32;
  const int tid = threadIdx.x & 255;
  const int first = (blockIdx.x % 2) * Columns;
  auto& z = chunk(p, blockIdx.x / 2, blockIdx.y);
  for (int x = tid; x < C * C; x += 256)
    copy_word<true>(&s.a[x % C][x / C], &z.w[x / C][x % C]);
  copies_done<true>();
  invert_columns<4>(s.a, first);
  for (int x = tid; x < C * Columns; x += 256)
    z.inverse[x / Columns][first + x % Columns] = s.a[x / Columns][x % Columns];
}
}  // namespace
TILED_ENTRY(compact256_solve, 256, SolveTiles, (solve_grouped(p, s)));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_bf16_factors(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaFactors<0>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  umma_factors<0>(p, s);
}
static_assert(sizeof(UmmaFactors<0>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_bf16_factors, 256, 1, 1, sizeof(UmmaFactors<0>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_bf16_wu(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaWu<0>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  umma_wu<0, true>(p, s);
}
static_assert(sizeof(UmmaWu<0>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_bf16_wu, 256, 1, 1, sizeof(UmmaWu<0>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_bf16_scan(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaScan<16, 128, 64, 0>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  umma_scan<0, 16, 128, 64, true>(p, s);
}
static_assert(sizeof(UmmaScan<16, 128, 64, 0>) + 1024 == 37888);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_bf16_scan, 256, 1, 1, sizeof(UmmaScan<16, 128, 64, 0>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_bf16_output(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaOutput<0>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  umma_output<0>(p, s);
}
static_assert(sizeof(UmmaOutput<0>) + 1024 == 19456);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_bf16_output, 256, 1, 1, sizeof(UmmaOutput<0>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

namespace {
// Register-held state leaves room for four resident 32-column scan CTAs.
// Operand casts and K8 product order match the shared-state pipeline.
template <int Width>
struct UmmaRegister {
  alignas(1024) float a[2][D * 32], b[2][Width * 32];
  float delta[C][Width + 4];
  alignas(16) uint64_t bar;
  uint32_t tmem;
};

template <int Products>
__device__ void umma_register_scan(const Qw4GdnPrefillParams& p, UmmaRegister<32>& s) {
  constexpr int Width = 32, WsDepth = 32, UpdateDepth = 32;
  static_assert(Products == 1 || Products == 3);
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % (D / Width)) * Width;
  const uint32_t seq = blockIdx.x / (D / Width), h = blockIdx.y, nc = p.tokens / C;
  const uint64_t state_at = (uint64_t(seq) * 32 + h) * D * D;
  umma_init(s.bar, s.tmem, Width);
  float state[Width / 2];
  const int row = tid % D, half = (tid / D) * (Width / 2);
  #pragma unroll
  for (int j = 0; j < Width / 2; j += 4) {
    const auto v = load_four(p.initial + state_at + row * D + n0 + half + j);
    state[j] = v.x; state[j + 1] = v.y; state[j + 2] = v.z; state[j + 3] = v.w;
  }
  __syncthreads();
  int phase = 0;
  for (uint32_t ci = 0; ci < nc; ++ci) {
    const uint32_t c = seq * nc + ci;
    auto& z = factor_chunk<true>(p, c, h);
    const float gamma = expf(z.g[C - 1]);

    #pragma unroll
    for (int j = 0; j < Width / 2; j += 4)
      *reinterpret_cast<float4*>(&z.state[row][n0 + half + j]) = {state[j], state[j + 1], state[j + 2], state[j + 3]};

    {
      for (int x = tid * 4; x < C * Width; x += 1024)
        *reinterpret_cast<float4*>(&s.delta[x / Width][x % Width]) = load_four(&z.u[x / Width][n0 + x % Width]);
    }
    for (int k0 = 0; k0 < D; k0 += WsDepth) {
      {
        const auto& cache = umma_prepared<Products, true, true>(p, c, h);
        {
          float4 pending[C * WsDepth / 1024];
          #pragma unroll
          for (int i = 0; i < C * WsDepth / 1024; ++i)
            pending[i] = load_four(&cache.w[0][0][0] + C * k0 + tid * 4 + i * 1024);
          asm volatile("" ::: "memory");
          #pragma unroll
          for (int i = 0; i < C * WsDepth / 1024; ++i) {
            const int x = tid * 4 + i * 1024;
            split_four<Products>(pending[i], s.a[0] + x, s.a[1] + x);
          }
        }
      }

      if (row >= k0 && row < k0 + WsDepth) {
        #pragma unroll
        for (int j = 0; j < Width / 2; ++j) {
          const int at = umma_k_offset<Width>(half + j, row - k0);
          const float hi = tf32(state[j]);
          s.b[0][at] = hi;
          if constexpr (Products == 3) s.b[1][at] = tf32(state[j] - hi);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, Width, WsDepth>(s.tmem, s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0);
      umma_wait<false>(s.bar, phase);
      phase ^= 1;
    }
    if (tid < 128) {
      const uint32_t lane = uint32_t((tid / 32) * 32) << 16;
      for (int n = 0; n < Width; n += 8) {
        float ws[8]; umma_load8(s.tmem + lane + n, ws);
        if (tid % 32 < 16) {
          const int r = (tid / 32) * 16 + tid % 32;
          const float* urow = &s.delta[r][n];
          const auto lo = load_four(urow), hi = load_four(urow + 4);
          const float u[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) s.delta[r][n + j] = u[j] - ws[j];
        }
      }
    }
    umma_sync();

    for (int x = tid * 4; x < C * Width; x += 1024) {
      const int r = x / Width, n = x % Width;
      *reinterpret_cast<float4*>(&z.delta[r][n0 + n]) = load_four(&s.delta[r][n]);
    }

    for (int k0 = 0; k0 < C; k0 += UpdateDepth) {
      {
        const auto& cache = umma_prepared<Products, true, true>(p, c, h);
        {
          float4 pending[D * UpdateDepth / 1024];
          #pragma unroll
          for (int i = 0; i < D * UpdateDepth / 1024; ++i)
            pending[i] = load_four(&cache.k[0][0][0] + D * k0 + tid * 4 + i * 1024);
          asm volatile("" ::: "memory");
          #pragma unroll
          for (int i = 0; i < D * UpdateDepth / 1024; ++i) {
            const int x = tid * 4 + i * 1024;
            split_four<Products>(pending[i], s.a[0] + x, s.a[1] + x);
          }
        }
      }

      for (int k = (tid / Width) * 4; k < UpdateDepth; k += (256 / Width) * 4) {
        const int n = tid % Width;
        const float4 raw = {s.delta[k0 + k][n], s.delta[k0 + k + 1][n],
                            s.delta[k0 + k + 2][n], s.delta[k0 + k + 3][n]};
        const int bt = umma_operand_offset<Products, Width>(n, k);
        split_four<Products>(raw, s.b[0] + bt, s.b[Products == 0 ? 0 : 1] + bt);
      }

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 128, Width, UpdateDepth>(s.tmem, s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0);
      umma_wait<false>(s.bar, phase);
      phase ^= 1;
    }
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      #pragma unroll
      for (int n = 0; n < Width / 2; n += 8) {
        float update[8]; umma_load8(s.tmem + lane + (half + n), update);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          state[n + j] = gamma * state[n + j] + update[j];
      }
    }
    umma_sync();
  }
  #pragma unroll
  for (int j = 0; j < Width / 2; j += 4)
    *reinterpret_cast<float4*>(p.final_state + state_at + row * D + n0 + half + j) =
        {state[j], state[j + 1], state[j + 2], state[j + 3]};
  umma_free(s.tmem, Width);
}
// Issue the strided global loads before consuming their values in TF32 casts.
template <int Products, bool Raw = false>
__device__ void optimized_wu(const Qw4GdnPrefillParams& p, UmmaWu<(Products == 0 ? 0 : 3)>& s) {
  static_assert(Products == 1 || Products == 3);
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % 2) * 64;
  const uint32_t c = blockIdx.x / 2, h = blockIdx.y;
  auto& z = factor_chunk<true>(p, c, h);
  umma_init(s.bar, s.tmem, 128);
  if (tid < C) {
    s.beta[tid] = p.beta[input_row(c, tid) * 32 + h];
    s.bg[tid] = s.beta[tid] * expf(z.g[tid]);
  }
  __syncthreads();
  int phase = 0;
  for (int k0 = 0; k0 < C; k0 += WuDepth) {
    #pragma unroll
    for (int i = 0; i < C * WuDepth / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / WuDepth, k = x % WuDepth;
      const int at = umma_operand_offset<Products, C>(r, k);
      split_four<Products>(load_four(&z.inverse[r][k0 + k]), s.operands[0] + at, s.operands[Products == 0 ? 0 : 1] + at);
    }
    for (int which = 0; which < 2; ++which) {
      {
        float4 pending[WuDepth / 16];
        #pragma unroll
        for (int i = 0; i < WuDepth / 16; ++i) {
          const int n = tid % 64, k = (tid / 64) * 4 + i * 16;
          const float* source = which == 0 ? &p.k[(input_row(c, k0 + k) * 16 + h / 2) * D + n0 + n]
                                           : &p.v[(input_row(c, k0 + k) * 32 + h) * D + n0 + n];
          const int stride = which == 0 ? 16 * D : 32 * D;
          pending[i] = {source[0], source[stride], source[2 * stride], source[3 * stride]};
        }
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int i = 0; i < WuDepth / 16; ++i) {
          const int n = tid % 64, k = (tid / 64) * 4 + i * 16;
          const float* scale = which == 0 ? s.bg : s.beta;
          const auto v = pending[i];
          const float4 raw = {scale[k0 + k] * v.x, scale[k0 + k + 1] * v.y, scale[k0 + k + 2] * v.z, scale[k0 + k + 3] * v.w};
          const int at = umma_operand_offset<Products, 64>(n, k);
          split_four<Products>(raw, s.operands[2] + at, s.operands[3] + at);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, 64, WuDepth>(s.tmem + which * 64,
          s.operands[0], s.operands[Products == 0 ? 0 : 1], s.operands[Products == 0 ? 1 : 2], s.operands[Products == 0 ? 1 : 3], s.bar, k0 != 0);
      umma_wait(s.bar, phase); phase ^= 1;
    }
  }
  {
    auto& cache = umma_prepared<Products, Raw, true>(p, c, h);
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      for (int tile = 0; tile < C / 16; ++tile) {
        const int n = tile * 16 + (tid / 128) * 8;
        float u[8]; umma_load8(s.tmem + lane + 64 + n, u);
        if (tid % 32 < 16) {
          const int r = ((tid % 128) / 32) * 16 + tid % 32;
          #pragma unroll
          for (int j = 0; j < 8; ++j) s.result[0][r][n + j] = u[j];
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C * C / 1024; ++i) {
      const int x = tid * 4 + i * 1024, r = x / C, n = x % C;
      *reinterpret_cast<float4*>(&z.u[r][n0 + n]) = load_four(&s.result[0][r][n]);
    }
    umma_sync();
    float* hi = &s.operands[0][0];
    float* lo = hi + C * C;
    {
      const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
      for (int tile = 0; tile < C / 16; ++tile) {
        const int n = tile * 16 + (tid / 128) * 8;
        float w[8]; umma_load8(s.tmem + lane + n, w);
        if (tid % 32 < 16) {
          const int r = ((tid % 128) / 32) * 16 + tid % 32;
          const int a = umma_operand_offset<Products, C>(r, n), b = umma_operand_offset<Products, C>(r, n + 4);
          if constexpr (Raw) {
            *reinterpret_cast<float4*>(hi + a) = {w[0], w[1], w[2], w[3]};
            *reinterpret_cast<float4*>(hi + b) = {w[4], w[5], w[6], w[7]};
          } else {
            split_four<Products>({w[0], w[1], w[2], w[3]}, hi + a, lo + a);
            split_four<Products>({w[4], w[5], w[6], w[7]}, hi + b, lo + b);
          }
        }
      }
    }
    umma_free(s.tmem, 128);
    #pragma unroll
    for (int i = 0; i < C * C / (Products == 0 ? 2 : 1) / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      *reinterpret_cast<float4*>(&cache.w[0][0][0] + C * n0 / (Products == 0 ? 2 : 1) + x) = load_four(hi + x);
      if constexpr (Products != 0 && !Raw) *reinterpret_cast<float4*>(&cache.w[1][0][0] + C * n0 / (Products == 0 ? 2 : 1) + x) = load_four(lo + x);
    }
    if (tid < C) s.bg[tid] = expf(z.g[C - 1] - z.g[tid]);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C / 16; ++i) {
      const int n = tid % 64, k = (tid / 64) * 4 + i * 16;
      const float* key = &p.k[(input_row(c, k) * 16 + h / 2) * D + n0 + n];
      const float4 raw = {s.bg[k] * key[0], s.bg[k + 1] * key[16 * D],
                          s.bg[k + 2] * key[32 * D], s.bg[k + 3] * key[48 * D]};
      const int at = umma_operand_offset<Products, C>(n, k);
      if constexpr (Raw) *reinterpret_cast<float4*>(hi + at) = raw;
      else split_four<Products>(raw, hi + at, lo + at);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < C * C / (Products == 0 ? 2 : 1) / 1024; ++i) {
      const int x = tid * 4 + i * 1024;
      const int at = (x / (C * 32)) * D * 32 + n0 * 32 + x % (C * 32);
      *reinterpret_cast<float4*>(&cache.k[0][0][0] + at) = load_four(hi + x);
      if constexpr (Products != 0 && !Raw) *reinterpret_cast<float4*>(&cache.k[1][0][0] + at) = load_four(lo + x);
    }
  }
}
template <int Products>
__device__ void optimized_output(const Qw4GdnPrefillParams& p, UmmaOutput<(Products == 0 ? 0 : 3)>& s) {
  static_assert(Products == 1 || Products == 3);
  constexpr int Depth = OutputDepth;
  constexpr int Width = UmmaOutput<(Products == 0 ? 0 : 3)>::Width;
  // Preserve the separate inter/intra rounding points and final f32 addition.
  constexpr int Accumulators = Products == 0 ? 1 : 2;
  const int tid = threadIdx.x & 255, n0 = (blockIdx.x % (D / Width)) * Width;
  const uint32_t c = blockIdx.x / (D / Width), h = blockIdx.y;
  auto& z = factor_chunk<true>(p, c, h);
  umma_init(s.bar, s.tmem, Accumulators * Width);
  if (tid < C) s.gamma[tid] = expf(z.g[tid]);
  __syncthreads();
  int phase = 0;
  for (int which = 0; which < 2; ++which) {
    const int depth = which == 0 ? D : C;
    for (int k0 = 0; k0 < depth; k0 += Depth) {
      float4 pending_a[C * Depth / 1024];
      {
        #pragma unroll
        for (int i = 0; i < C * Depth / 1024; ++i) {
          const int x = tid * 4 + i * 1024, r = x / Depth, k = x % Depth;
          pending_a[i] = which == 0 ? load_four(&p.q[(input_row(c, r) * 16 + h / 2) * D + k0 + k]) : load_four(&z.qk[r][k0 + k]);
        }
        asm volatile("" ::: "memory");
      }
      #pragma unroll
      for (int i = 0; i < C * Depth / 1024; ++i) {
        const int x = tid * 4 + i * 1024;
        const int r = x / Depth, k = x % Depth;
        const auto a = [&]() {
          return which == 0 ? scale_four(pending_a[i], s.gamma[r]) : pending_a[i];
        }();
        const int at = umma_operand_offset<Products, C>(r, k);
        split_four<Products>(a, s.a[0] + at, s.a[Products == 0 ? 0 : 1] + at);
      }
      {
        float4 pending[Depth / ((256 / Width) * 4)];
        #pragma unroll
        for (int i = 0; i < Depth / ((256 / Width) * 4); ++i) {
          const int n = tid % Width, k = (tid / Width) * 4 + i * ((256 / Width) * 4);
          const float* b = which == 0 ? &z.state[k0 + k][n0 + n] : &z.delta[k0 + k][n0 + n];
          pending[i] = {b[0], b[D], b[2 * D], b[3 * D]};
        }
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int i = 0; i < Depth / ((256 / Width) * 4); ++i) {
          const int n = tid % Width, k = (tid / Width) * 4 + i * ((256 / Width) * 4);
          const int at = umma_operand_offset<Products, Width>(n, k);
          split_four<Products>(pending[i], s.b[0] + at, s.b[Products == 0 ? 0 : 1] + at);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      umma_sync();
      umma_dot<Products, 64, Width, Depth>(s.tmem + (Products == 0 ? 0 : which * Width),
          s.a[0], s.a[Products == 0 ? 0 : 1], s.b[0], s.b[Products == 0 ? 0 : 1], s.bar, k0 != 0 || (Products == 0 && which == 1));
      umma_wait(s.bar, phase);
      phase ^= 1;
    }
  }
  {
    const uint32_t lane = uint32_t(((tid % 128) / 32) * 32) << 16;
    for (int tile = 0; tile < Width / 32; ++tile) {
      const int n = tile * 32 + (tid / 128) * 16;
      float inter[16], intra[16];
      umma_load16(s.tmem + lane + n, inter);
      if constexpr (Products != 0) umma_load16(s.tmem + lane + Width + n, intra);
      if (tid % 32 < 16) {
        const int r = ((tid % 128) / 32) * 16 + tid % 32;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if constexpr (Products == 0) s.result[r][n + j] = inter[j];
          else s.result[r][n + j] = inter[j] + intra[j];
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < C * Width / 1024; ++i) {
    const int x = tid * 4 + i * 1024, r = x / Width, n = x % Width;
    const float4 raw = load_four(&s.result[r][n]);
    const uint64_t at = (input_row(c, r) * 32 + h) * D + n0 + n;
    *reinterpret_cast<float4*>(p.raw_output + at) = raw;
    const auto rounded = [](float v) {
      const uint32_t bits = __float_as_uint(v);
      return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    };
    *reinterpret_cast<float4*>(p.output + at) = {rounded(raw.x), rounded(raw.y), rounded(raw.z), rounded(raw.w)};
  }
  umma_free(s.tmem, Accumulators * Width);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_compact_factors(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaFactors<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_factors<3, true>(p, s); else umma_factors<1, true>(p, s);
}
static_assert(sizeof(UmmaFactors<>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_compact_factors, 256, 1, 1, sizeof(UmmaFactors<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_compact_wu(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaWu<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) optimized_wu<3>(p, s); else optimized_wu<1>(p, s);
}
static_assert(sizeof(UmmaWu<>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_compact_wu, 256, 1, 1, sizeof(UmmaWu<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_compact_scan(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaScan<16, 128, 64>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_cached_pipeline<3, 16, true>(p, s); else umma_cached_pipeline<1, 16, true>(p, s);
}
static_assert(sizeof(UmmaScan<16, 128, 64>) + 1024 == 99328);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_compact_scan, 256, 1, 1, sizeof(UmmaScan<16, 128, 64>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_compact_output(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaOutput<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) optimized_output<3>(p, s); else optimized_output<1>(p, s);
}
static_assert(sizeof(UmmaOutput<>) + 1024 == 100352);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_compact_output, 256, 1, 1, sizeof(UmmaOutput<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_gdn_umma_batch_wu(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaWu<>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) optimized_wu<3, true>(p, s); else optimized_wu<1, true>(p, s);
}
static_assert(sizeof(UmmaWu<>) + 1024 == 36864);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_batch_wu, 256, 1, 1, sizeof(UmmaWu<>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));

extern "C" __global__ void __launch_bounds__(256, 4)
    eidola_qwen4_gdn_umma_batch_scan(const __grid_constant__ Qw4GdnPrefillParams p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_address(memory);
  auto& s = *reinterpret_cast<UmmaRegister<32>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  if (p.tf32_products == 3) umma_register_scan<3>(p, s); else umma_register_scan<1>(p, s);
}
static_assert(sizeof(UmmaRegister<32>) + 1024 == 52224);
EIDOLA_KERNEL_META(eidola_qwen4_gdn_umma_batch_scan, 256, 1, 1, sizeof(UmmaRegister<32>) + 1024, 1, 1, 1,
                   sizeof(Qw4GdnPrefillParams));
