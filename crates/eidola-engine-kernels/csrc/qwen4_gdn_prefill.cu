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
