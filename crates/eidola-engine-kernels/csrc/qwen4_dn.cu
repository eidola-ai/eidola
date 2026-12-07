// The Qwen4 DeltaNet's step around its recurrence (`qwen4_dn.cuh`): one launch
// before the recurrence and one after it, each entry its bodies placed on a
// one-dimensional grid. Both are built without contraction; their fused
// multiply-adds in SASS are ptxas's expansions of the division and square
// root, and their PTX holds none (`tests/manifest.rs`).
//
// Every entry first waits on the grids before it and then releases the
// kernel after it (`qwen4_pdl.cuh`).
//
// Grids (x):
//
// - `eidola_qwen4_dn_in`: positions · k_heads blocks of `qwk::dn_prep_block`'s
//   values, (position, key head) position by position, then a block an item
//   of `conv`, then of `ab`.
// - `eidola_qwen4_dn_out`: a block an item of `copy`'s groups in order, then
//   ⌈rows · v_heads / 4⌉ blocks of the gated norm, a warp a (row, head)
//   numbered row by row.
// - `eidola_qwen4_dn_in_vec`: blocks of `q4k::kDnVecThreads`, positions ·
//   ⌈k_heads / 4⌉ of the per-position values, (position, four key heads)
//   position by position, then a block an item of `conv`, then of `ab`.
// - `eidola_qwen4_dn_out_vec`: blocks of `q4k::kDnVecThreads`, an item of
//   `copy`'s groups in order, then rows · ⌈v_heads / 8⌉ of the gated norm,
//   (row, eight value heads) row by row.
//
// The `_fast` entries are their namesakes with the logistic functions' f32
// path (`sigmoid_r` in `qwen4_ops.cuh`), for the fast profile.

#include "eidola_kernel.cuh"
#include "qwen4_dn.cuh"
#include "qwen4_pdl.cuh"

template <bool kFast>
__device__ __forceinline__ void dn_in_entry(const Qw4DnInParams& p) {
  __shared__ q4k::DnInShared sh;
  const uint32_t prep = q4k::dn_in_prep_blocks(p);
  if (blockIdx.x < prep) {
    q4k::dn_in_block<kFast>(p, blockIdx.x / p.prep.k_heads, blockIdx.x % p.prep.k_heads,
                            ds::Par{}, sh);
  } else {
    q4k::dn_in_copy(p, blockIdx.x - prep, ds::Par{});
  }
}

template <bool kFast>
__device__ __forceinline__ void dn_out_entry(const Qw4DnOutParams& p) {
  __shared__ qwk::DnNormShared sh[qwk::kDnNormItems];
  const uint32_t copies = q4k::dn_out_copy_blocks(p);
  if (blockIdx.x < copies) {
    q4k::dn_out_copy(p, blockIdx.x, ds::Par{});
    return;
  }
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x - copies) * qwk::kDnNormItems + w;
  q4k::dn_out_norm<kFast>(p, item, qwk::WarpPar{}, sh[w]);
}

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_in(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_in_fast(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_fast, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_out(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_out_fast(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_fast, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

template <bool kFast>
__device__ __forceinline__ void dn_in_vec_entry(const Qw4DnInParams& p) {
  __shared__ q4k::DnInVecShared sh;
  const uint32_t prep = q4k::dn_in_vec_prep_blocks(p);
  if (blockIdx.x < prep) {
    q4k::dn_in_vec_block<kFast>(p, blockIdx.x, ds::Par{}, sh);
  } else {
    q4k::dn_in_vec_copy(p, blockIdx.x - prep, ds::Par{});
  }
}

template <bool kFast>
__device__ __forceinline__ void dn_out_vec_entry(const Qw4DnOutParams& p) {
  __shared__ q4k::DnOutVecShared sh;
  const uint32_t copies = q4k::dn_out_copy_blocks(p);
  if (blockIdx.x < copies) {
    q4k::dn_out_vec_copy(p, blockIdx.x, ds::Par{});
    return;
  }
  q4k::dn_out_vec_norm<kFast>(p, blockIdx.x - copies, ds::Par{}, sh);
}

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_in_vec(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_in_vec_fast(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec_fast, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_vec(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_vec_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_vec, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_vec_fast(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_vec_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_vec_fast, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));
