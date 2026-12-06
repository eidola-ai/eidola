// Handoff probe for a persistent decode kernel: what one SM's result costs to
// reach another inside one kernel, against the same work as a chain of
// programmatic dependent launches. Not used by the engine; run by
// `examples/qwen4_pk_probe.rs`.
//
// - `eidola_qwen4_pk_pingpong`: block 0 and block `partner` bounce one counter
//   `stages` times (a release store, an acquire load), block 0 timing the
//   round trips on `%globaltimer`.
// - `eidola_qwen4_pk_stages`: one block an SM (the launch's dynamic shared
//   memory leaves room for no second), `stages` dependent stages through one
//   monotonic counter: in each, blocks below `producers` do the stage's work
//   and add one to the counter, and every block waits for the counter to reach
//   the stage's producers before its next stage. Block 0 times the stages.
// - `eidola_qwen4_pk_stage`: stage `stage`'s work as one launch of
//   `producers` blocks, waiting on the grid before it (`griddepcontrol.wait`).
//
// A stage's work, with `k` > 0: a square BF16 GEMV, `y = W x`, `k` wide, its
// rows split evenly over the producers, a warp a row; `x` alternates between
// the two halves of `x`, and the stage's weight is copy `stage % copies` of
// the pool, so that a pool larger than the cache keeps every read in memory.
// With `prefetch`, a producer asks the cache for its rows of the stage's
// weight before it waits.
//
// Every wait gives up after `spin_limit` polls, or once another block has: it
// sets status bit 1 and the block exits. `out[0]` and `out[1]` are block 0's
// start and end times in nanoseconds (zero if it gave up), `out[2 + b]` block
// `b`'s SM.

#include <cstdint>
#include <cuda_bf16.h>

#include "eidola_kernel.cuh"

struct PkParams {
  uint32_t* counter;
  uint32_t* status;
  unsigned long long* out;
  const __nv_bfloat16* w;  // [copies][k][k]
  float* x;                // [2][k]
  uint32_t stages;
  uint32_t producers;
  uint32_t k;
  uint32_t copies;
  uint32_t prefetch;
  uint32_t backoff_ns;
  uint32_t partner;
  uint32_t stage;
  unsigned long long spin_limit;
};
static_assert(sizeof(PkParams) == 80, "PkParams layout");

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// Dynamic shared memory of the persistent entries: more than half an SM's, so
// that each SM holds one block.
constexpr int kOneBlockSmem = 160 * 1024;

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t smid() {
  uint32_t s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_relaxed(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void add_release(uint32_t* p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Polls `c` until it reaches `target`; false (status set) past the bound or
// once another block has given up.
__device__ __forceinline__ bool wait_for(const PkParams& p, const uint32_t* c, uint32_t target) {
  unsigned long long polls = 0;
  while (ld_acquire(c) < target) {
    if (++polls > p.spin_limit) {
      atomicOr(p.status, 1u);
      return false;
    }
    if ((polls & 1023) == 0 && ld_relaxed(p.status) != 0) return false;
    if (p.backoff_ns != 0) __nanosleep(p.backoff_ns);
  }
  return true;
}

// Block `b`'s first row (`b · k` fits 32 bits: at most an SM count times 2,048).
__device__ __forceinline__ uint32_t rows_lo(const PkParams& p, uint32_t b) {
  return b * p.k / p.producers;
}

__device__ __forceinline__ const __nv_bfloat16* weight(const PkParams& p, uint32_t s) {
  return p.w + static_cast<size_t>(s % p.copies) * p.k * p.k;
}

// Block `b`'s rows of stage `s`'s weight into the cache: lane l of a row's
// warp its 128-byte line l, l + 32, ...
__device__ void prefetch_rows(const PkParams& p, uint32_t s, uint32_t b) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const char* w = reinterpret_cast<const char*>(weight(p, s));
  const uint32_t lines = p.k * 2 / 128;
  for (uint32_t r = rows_lo(p, b) + warp; r < rows_lo(p, b + 1); r += kWarps) {
    for (uint32_t l = lane; l < lines; l += 32) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(w + (static_cast<size_t>(r) * p.k * 2 + l * 128)));
    }
  }
}

// Block `b`'s rows of stage `s`: `x[(s + 1) % 2] = W x[s % 2]`, eight values a
// lane a step, `x` read from the cache (other SMs wrote it).
__device__ void gemv_rows(const PkParams& p, uint32_t s, uint32_t b) {
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const __nv_bfloat16* w = weight(p, s);
  const float* xin = p.x + static_cast<size_t>(s % 2) * p.k;
  float* xout = p.x + static_cast<size_t>((s + 1) % 2) * p.k;
  for (uint32_t r = rows_lo(p, b) + warp; r < rows_lo(p, b + 1); r += kWarps) {
    const uint4* row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(r) * p.k);
    float acc = 0.f;
    for (uint32_t i = lane; i < p.k / 8; i += 32) {
      const uint4 v = __ldg(row + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
      const float4 x0 = __ldcg(reinterpret_cast<const float4*>(xin + i * 8));
      const float4 x1 = __ldcg(reinterpret_cast<const float4*>(xin + i * 8 + 4));
      const float2 a = __bfloat1622float2(h[0]), c = __bfloat1622float2(h[1]);
      const float2 d = __bfloat1622float2(h[2]), e = __bfloat1622float2(h[3]);
      acc += a.x * x0.x + a.y * x0.y + c.x * x0.z + c.y * x0.w;
      acc += d.x * x1.x + d.y * x1.y + e.x * x1.z + e.y * x1.w;
    }
    for (int o = 16; o > 0; o /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) __stcg(xout + r, acc * 0x1p-6f);
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_pk_pingpong(PkParams p) {
  const uint32_t b = blockIdx.x;
  if (threadIdx.x != 0) return;
  p.out[2 + b] = smid();
  if (b == 0) {
    const unsigned long long t0 = globaltimer();
    for (uint32_t i = 0; i < p.stages; ++i) {
      st_release(p.counter, 2 * i + 1);
      if (!wait_for(p, p.counter, 2 * i + 2)) return;
    }
    p.out[0] = t0;
    p.out[1] = globaltimer();
  } else if (b == p.partner) {
    for (uint32_t i = 0; i < p.stages; ++i) {
      if (!wait_for(p, p.counter, 2 * i + 1)) return;
      st_release(p.counter, 2 * i + 2);
    }
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_pk_pingpong, kThreads, 1, 1, kOneBlockSmem, 1, 1, 1,
                   sizeof(PkParams));

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_pk_stages(PkParams p) {
  __shared__ int gave_up;
  const uint32_t b = blockIdx.x;
  const bool producer = b < p.producers;
  if (threadIdx.x == 0) p.out[2 + b] = smid();
  const unsigned long long t0 = globaltimer();
  for (uint32_t s = 0; s < p.stages; ++s) {
    if (producer && p.k != 0 && p.prefetch != 0) prefetch_rows(p, s, b);
    if (threadIdx.x == 0) gave_up = !wait_for(p, p.counter, s * p.producers);
    __syncthreads();
    const bool quit = gave_up;
    __syncthreads();
    if (quit) return;
    if (producer) {
      if (p.k != 0) gemv_rows(p, s, b);
      __syncthreads();
      if (threadIdx.x == 0) add_release(p.counter, 1);
    }
  }
  if (b == 0 && threadIdx.x == 0 && wait_for(p, p.counter, p.stages * p.producers)) {
    p.out[0] = t0;
    p.out[1] = globaltimer();
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_pk_stages, kThreads, 1, 1, kOneBlockSmem, 1, 1, 1,
                   sizeof(PkParams));

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_pk_stage(PkParams p) {
  const uint32_t b = blockIdx.x;
  if (p.k != 0 && p.prefetch != 0) prefetch_rows(p, p.stage, b);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (p.k != 0) gemv_rows(p, p.stage, b);
}
EIDOLA_KERNEL_META(eidola_qwen4_pk_stage, kThreads, 1, 1, 0, 1, 1, 1, sizeof(PkParams));
