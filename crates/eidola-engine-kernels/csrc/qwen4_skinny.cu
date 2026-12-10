// Qwen4's BF16 projections at a few rows (up to 8): `D = X · Wᵀ` with the
// weight's rows as the 16-row side of an `mma.sync` m16n8k16 and the activation
// rows as its 8-wide side.
//
// - `eidola_qwen4_skinny`: (⌈n / 16⌉, splits), one warp a block, each block 16
//   weight rows over one range of K.
// - `eidola_qwen4_skinny_reordered`: the same, with the four 16-wide blocks of K
//   in each stage taken last first. No step launches it: it differs from the
//   production GEMM only in its order over K, and the device test holds it
//   unequal, so that the test is seen to depend on that order.
//
// Each output element is one f32 accumulator, zero at the start of its range of
// K, into which the MMA adds the products of each 16-wide block of K in K
// order: the arithmetic of the CUTLASS instances (`cutlass_bf16_gemm*.cu`),
// whose tcgen05 MMA adds 16-wide blocks of K in K order into one accumulator.
// That the two tensor-core paths sum a block alike is a fact of the hardware,
// not of this source: `eidola-engine-cuda`'s `tests/qwen4_cutlass.rs`
// (`skinny_gemm_equals_the_production_gemm`) asserts every output's bits equal
// to the production instance's for each shape and form this kernel serves.
//
// A block streams its 16 weight rows and the 8 activation rows through 12
// stages of shared memory (64 of K a stage: 2 KB of weight and 1 KB of
// activations, each row's 16-byte chunks swizzled so that `ldmatrix` reads
// without bank conflicts), eleven stages in flight. The weight is written once,
// at load, so the block issues its first stages' weight before the
// grid-dependency wait; it reads the activations, which the kernel before it
// writes, only after the wait.
//
// The weight's rows past `n` are read as its last row and never stored; the
// activation rows past `rows` are zero. The output is BF16 rows, the sum over
// the whole of K rounded once (round to nearest even), or one f32 array per
// range of K.
//
// `eidola_qwen4_skinny_mixer`: (⌈hidden / 4E⌉), the mixer's up projection with
// what comes before and after it (`Qw4MixerUpParams`, `q4k::mixer_*` in
// `qwen4_ops.cuh`), four warps a block. Each warp's tile is 16 weight rows,
// `E = 16 / S` elements of each of the `S` streams. The block reads every
// stage's weight before the grid-dependency wait, then computes the
// activations from the down projection into its stages (block 0 writes β
// too); each warp adds its tile's products over K as above, holds `u` rounded
// to BF16, as `eidola_qwen4_skinny` stores it, in shared memory and writes its
// elements' block input. K, the bottleneck's rank, is a multiple of 16 up to
// 256: a last stage's blocks of 16 past it are neither read nor added.
//
// `eidola_qwen4_skinny_route`: `eidola_qwen4_skinny`'s grid and blocks over the
// router's logits (BF16 rows, one range of K), then the router: each block
// counts itself finished on `done` (its stores released to the device), and the
// last to finish (acquiring every other's) runs `q4k::route_block` over every
// row in turn, its warp the router's 256 threads eight a lane, on the shared
// memory its stages are done with, and sets `done` back to zero.

#include <cuda_bf16.h>

#include "eidola_kernel.cuh"
#include "qwen4_abi.cuh"
#include "qwen4_moe.cuh"
#include "qwen4_ops.cuh"
#include "qwen4_pdl.cuh"

namespace q4s {

constexpr uint32_t kThreads = 32;
constexpr uint32_t kRows = 8;     // activation rows: the MMA's N
constexpr uint32_t kCols = 16;    // weight rows a block computes: the MMA's M
constexpr uint32_t kStageK = 64;  // K a stage holds
constexpr uint32_t kStages = 12;
constexpr uint32_t kWeightBytes = kCols * kStageK * 2;
constexpr uint32_t kStageBytes = kWeightBytes + kRows * kStageK * 2;
constexpr uint32_t kSmem = kStages * kStageBytes;

// 16 bytes from `src`, or (`fill`) zeros.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool fill = false) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
               "r"(fill ? 0u : 16u)
               : "memory");
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Every group but the newest `kStages - 2` complete.
__device__ __forceinline__ void cp_wait_oldest() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2) : "memory");
}

// The 16-byte chunk `cc` of row `r` of a stage's 128-byte rows.
__device__ __forceinline__ uint32_t chunk_at(uint32_t r, uint32_t cc) {
  return r * 128 + ((cc ^ (r & 7)) * 16);
}

// A stage's 16 weight rows × 64 of K from `k0` into `buf`.
__device__ __forceinline__ void load_weight(uint32_t buf, const Qw4SkinnyParams& p, uint32_t n0,
                                            uint32_t k0, uint32_t lane) {
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t c = lane + kThreads * i;
    const uint32_t r = c / 8, cc = c % 8;
    const uint32_t row = min(n0 + r, p.n - 1);
    cp_async16(buf + chunk_at(r, cc), p.w + static_cast<uint64_t>(row) * p.k + k0 + 8 * cc);
  }
}

// A stage's 8 activation rows × 64 of K from `k0`, after the weight's: zeros past
// `rows`.
__device__ __forceinline__ void load_x(uint32_t buf, const Qw4SkinnyParams& p, uint32_t k0,
                                       uint32_t lane) {
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t c = lane + kThreads * i;
    const uint32_t r = c / 8, cc = c % 8;
    const bool live = r < p.rows;
    cp_async16(buf + kWeightBytes + chunk_at(r, cc),
               p.x + static_cast<uint64_t>(live ? r : 0) * p.k + k0 + 8 * cc, !live);
  }
}

// The A fragment of the stage's 16-wide block `j` of K: weight rows 0-7 and
// 8-15 of its K 0-7, then of its K 8-15 (`mma.sync`'s a0..a3).
__device__ __forceinline__ void load_a(uint32_t buf, uint32_t j, uint32_t lane, uint32_t a[4]) {
  const uint32_t q = lane >> 3, r = (lane & 7) + 8 * (q & 1);
  const uint32_t addr = buf + chunk_at(r, 2 * j + (q >> 1));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr));
}

// The B fragment of block `j`: activation rows 0-7 of its K 0-7, then of its K
// 8-15 (b0, b1), from lanes 0-15's addresses.
__device__ __forceinline__ void load_b(uint32_t buf, uint32_t j, uint32_t lane, uint32_t b[2]) {
  const uint32_t q = (lane >> 3) & 1, r = lane & 7;
  const uint32_t addr = buf + kWeightBytes + chunk_at(r, 2 * j + q);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b[0]), "=r"(b[1])
               : "r"(addr));
}

__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool Reordered>
__device__ __forceinline__ void skinny(const Qw4SkinnyParams& p, uint32_t lane, uint32_t smem) {
  const uint32_t n0 = blockIdx.x * kCols;
  const uint32_t split = blockIdx.y;
  const uint32_t kr = p.k / p.splits;
  const uint32_t kbase = split * kr;
  const uint32_t stages = kr / kStageK;
  // The weight of the first stages before the wait, uncommitted: the first group
  // holds them with stage 0's activations.
  for (uint32_t t = 0; t + 1 < kStages && t < stages; ++t) {
    load_weight(smem + t * kStageBytes, p, n0, kbase + t * kStageK, lane);
  }
  q4k::pdl_enter();
  for (uint32_t t = 0; t + 1 < kStages; ++t) {
    if (t < stages) load_x(smem + t * kStageBytes, p, kbase + t * kStageK, lane);
    cp_commit();
  }
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t s = 0; s < stages; ++s) {
    cp_wait_oldest();
    __syncwarp();
    // The freed stage starts loading before this stage's MMA chain. Its slot
    // differs from the one read below; each accumulator keeps its K order.
    const uint32_t t = s + kStages - 1;
    if (t < stages) {
      const uint32_t next = smem + (t % kStages) * kStageBytes;
      load_weight(next, p, n0, kbase + t * kStageK, lane);
      load_x(next, p, kbase + t * kStageK, lane);
    }
    cp_commit();
    const uint32_t buf = smem + (s % kStages) * kStageBytes;
#pragma unroll
    for (uint32_t jj = 0; jj < 4; ++jj) {
      const uint32_t j = Reordered ? 3 - jj : jj;
      uint32_t a[4], b[2];
      load_a(buf, j, lane, a);
      load_b(buf, j, lane, b);
      mma(c, a, b[0], b[1]);
    }
    __syncwarp();
  }
  const uint32_t gid = lane >> 2, tig = lane & 3;
  // c0, c1: weight row `gid`, activation rows `2 tig`, `2 tig + 1`; c2, c3: weight
  // row `gid + 8`.
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t col = n0 + gid + 8 * (i >> 1);
    const uint32_t row = 2 * tig + (i & 1);
    if (col >= p.n || row >= p.rows) continue;
    const uint64_t at = static_cast<uint64_t>(row) * p.n + col;
    if (p.out_f32 != 0) {
      static_cast<float*>(p.out)[static_cast<uint64_t>(split) * p.rows * p.n + at] = c[i];
    } else {
      static_cast<uint16_t*>(p.out)[at] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i]));
    }
  }
}

// ---- the mixer's up projection ----

// Stages of the mixer's GEMM, the most K (its rank) it takes: each stage a
// tile's 16 weight rows for every warp, then the 8 activation rows.
constexpr uint32_t kMixerStages = 4;
constexpr uint32_t kMixerStageBytes = q4k::kMixerWarps * kWeightBytes + kRows * kStageK * 2;
constexpr uint32_t kMixerSmem = kMixerStages * kMixerStageBytes;
static_assert(q4k::kMixerTile == kCols && q4k::kMixerRows == kRows, "the mixer's tile is the GEMM's");
static_assert(q4k::kMixerThreads == kCols * 8, "a thread a 16-byte chunk of each tile's stage");
static_assert(kMixerStages * kStageK == q4k::kMixerSpan, "a thread's columns cover the stages");

// Every group complete.
__device__ __forceinline__ void cp_wait_all() {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

// The B fragment of block `j` of the activations at `act` (`load_b`).
__device__ __forceinline__ void load_b_at(uint32_t act, uint32_t j, uint32_t lane, uint32_t b[2]) {
  const uint32_t q = (lane >> 3) & 1, r = lane & 7;
  const uint32_t addr = act + chunk_at(r, 2 * j + q);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(b[0]), "=r"(b[1])
               : "r"(addr));
}

// Activation `col` of row `r` into its stage.
__device__ __forceinline__ void store_act(uint32_t smem, uint32_t r, uint32_t col, uint16_t v) {
  const uint32_t kk = col % kStageK;
  const uint32_t addr = smem + (col / kStageK) * kMixerStageBytes +
                        q4k::kMixerWarps * kWeightBytes + chunk_at(r, kk / 8) + (kk % 8) * 2;
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory");
}

__device__ __forceinline__ void mixer_up(const Qw4MixerUpParams& p, uint32_t t, uint32_t smem,
                                         uint16_t (&u)[q4k::kMixerWarps][kCols][kRows]) {
  const uint32_t warp = t / kThreads, lane = t % kThreads;
  const uint32_t tile = blockIdx.x * q4k::kMixerWarps + warp;
  const uint32_t k = p.act.rank;
  const uint32_t stages = (k + kStageK - 1) / kStageK;
  // Chunk `t` of each warp's tile at every stage: weight row `t / 8`, K `8 (t % 8)`.
  for (uint32_t w = 0; w < q4k::kMixerWarps; ++w) {
    const uint32_t row = q4k::mixer_up_row(p, blockIdx.x * q4k::kMixerWarps + w, t / 8);
    const uint16_t* src = p.w + static_cast<uint64_t>(row) * k + 8 * (t % 8);
    for (uint32_t s = 0; s < stages; ++s) {
      if (s * kStageK + 8 * (t % 8) >= k) break;
      cp_async16(smem + s * kMixerStageBytes + w * kWeightBytes + chunk_at(t / 8, t % 8),
                 src + s * kStageK);
    }
  }
  cp_commit();
  q4k::pdl_enter();
  // The `Hn` of this lane's first output, read with the activations' inputs.
  uint32_t orow, oi;
  float hn[QW4_STREAMS_MAX];
  if (q4k::mixer_output(p, tile, lane, orow, oi)) q4k::mixer_hn(p, orow, oi, hn);
  for (uint32_t r = 0; r < p.act.rows; ++r) {
    q4k::mixer_act_cols(p.act, r, t, [&](uint32_t col, uint16_t a) {
      if (col < k) store_act(smem, r, col, a);
    });
  }
  if (blockIdx.x == 0) {
    for (uint32_t r = 0; r < p.act.rows; ++r) q4k::mixer_beta(p.act, r, t);
  }
  cp_wait_all();
  __syncthreads();
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t s = 0; s < kMixerStages; ++s) {
    if (s >= stages) break;
    const uint32_t buf = smem + s * kMixerStageBytes;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      // A last stage holds K in blocks of 16; the blocks past it are never read.
      if (s * kStageK + 16 * j >= k) break;
      uint32_t a[4], b[2];
      load_a(buf + warp * kWeightBytes, j, lane, a);
      load_b_at(buf + q4k::kMixerWarps * kWeightBytes, j, lane, b);
      mma(c, a, b[0], b[1]);
    }
  }
  // `u` rounded to BF16 as `eidola_qwen4_skinny` stores it: c0, c1 weight row
  // `gid`, activation rows `2 tig`, `2 tig + 1`; c2, c3 weight row `gid + 8`.
  const uint32_t gid = lane >> 2, tig = lane & 3;
  for (uint32_t i = 0; i < 4; ++i) {
    u[warp][gid + 8 * (i >> 1)][2 * tig + (i & 1)] = __bfloat16_as_ushort(__float2bfloat16_rn(c[i]));
  }
  __syncwarp();
  for (uint32_t o = lane; o < q4k::mixer_elements(p) * kRows; o += kThreads) {
    uint32_t row, i;
    if (!q4k::mixer_output(p, tile, o, row, i)) continue;
    if (o != lane) q4k::mixer_hn(p, row, i, hn);
    q4k::mixer_store(p, o, row, i, u[warp], hn);
  }
}

// `q4k::route_block`'s 256 threads on one warp: lane `l` runs threads `l, l +
// 32, …` of each phase in turn, the phase over when every lane is. Each phase
// writes only its own threads' places and reads only what a phase before it
// wrote, so the order within a phase is not seen.
struct RouteWarpPar {
  template <class F>
  __device__ __forceinline__ void run(F phase) const {
    for (uint32_t t = threadIdx.x; t < q4k::kRouteThreads; t += kThreads) phase(t);
    __syncwarp();
  }
};
static_assert(sizeof(q4k::RouteShared) <= kSmem, "the router's shared memory in the stages'");

// Whether this block is the grid's last to finish its stores: lane 0 counts it
// on `done` with release and acquire, so the last block reads every other's
// stores; the last sets `done` back to zero for the next launch.
__device__ __forceinline__ bool last_block(uint32_t* done) {
  __syncwarp();
  uint32_t before = 0;
  if (threadIdx.x == 0) {
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                 : "=r"(before)
                 : "l"(done)
                 : "memory");
  }
  before = __shfl_sync(0xffffffffu, before, 0);
  const bool last = before + 1 == gridDim.x * gridDim.y;
  if (last && threadIdx.x == 0) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" ::"l"(done) : "memory");
  }
  __syncwarp();
  return last;
}

}  // namespace q4s

extern "C" __global__ void __launch_bounds__(q4s::kThreads)
    eidola_qwen4_skinny(const __grid_constant__ Qw4SkinnyParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  q4s::skinny<false>(p, threadIdx.x, static_cast<uint32_t>(__cvta_generic_to_shared(smem)));
}
EIDOLA_KERNEL_META(eidola_qwen4_skinny, q4s::kThreads, 1, 1, q4s::kSmem, 1, 1, 1,
                   sizeof(Qw4SkinnyParams));

extern "C" __global__ void __launch_bounds__(q4s::kThreads)
    eidola_qwen4_skinny_reordered(const __grid_constant__ Qw4SkinnyParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  q4s::skinny<true>(p, threadIdx.x, static_cast<uint32_t>(__cvta_generic_to_shared(smem)));
}
EIDOLA_KERNEL_META(eidola_qwen4_skinny_reordered, q4s::kThreads, 1, 1, q4s::kSmem, 1, 1, 1,
                   sizeof(Qw4SkinnyParams));

extern "C" __global__ void __launch_bounds__(q4k::kMixerThreads)
    eidola_qwen4_skinny_mixer(const __grid_constant__ Qw4MixerUpParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ uint16_t u[q4k::kMixerWarps][q4s::kCols][q4s::kRows];
  q4s::mixer_up(p, threadIdx.x, static_cast<uint32_t>(__cvta_generic_to_shared(smem)), u);
}
EIDOLA_KERNEL_META(eidola_qwen4_skinny_mixer, q4k::kMixerThreads, 1, 1, q4s::kMixerSmem, 1, 1, 1,
                   sizeof(Qw4MixerUpParams));

extern "C" __global__ void __launch_bounds__(q4s::kThreads)
    eidola_qwen4_skinny_route(const __grid_constant__ Qw4SkinnyRouteParams p) {
  extern __shared__ __align__(128) unsigned char smem[];
  q4s::skinny<false>(p.gemm, threadIdx.x, static_cast<uint32_t>(__cvta_generic_to_shared(smem)));
  asm volatile("cp.async.wait_all;" ::: "memory");
  if (!q4s::last_block(p.done)) return;
  q4k::RouteShared& sh = *reinterpret_cast<q4k::RouteShared*>(smem);
  for (uint32_t row = 0; row < p.route.rows; ++row) {
    q4k::route_block(p.route, row, q4s::RouteWarpPar{}, sh);
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_skinny_route, q4s::kThreads, 1, 1, q4s::kSmem, 1, 1, 1,
                   sizeof(Qw4SkinnyRouteParams));
