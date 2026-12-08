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
// - `eidola_qwen4_dn_in_vec`: blocks of `q4k::kDnVecThreads`, four key
//   heads per position, then a block per convolution copy, then eight gate
//   rows per block, sharing source loads with their staging copies. The
//   `_wide` entry prepares eight heads per position with four-channel pieces.
//   These entries require the released 16/32 heads of width 128; retained
//   `_reference` entries accept general heads and copy gate rows separately.
// - `eidola_qwen4_dn_out_vec`: blocks of `q4k::kDnVecThreads`, an item of
//   `copy`'s groups in order, then rows · ⌈v_heads / 8⌉ of the gated norm,
//   (row, eight value heads) row by row. The `_model` and `_wide` output
//   entries require 32 value heads of width 128, with eight and sixteen heads
//   per block respectively; the general vector entry is retained unchanged.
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

template <bool kFast, bool kCoalesced = true, bool kWide = false>
__device__ __forceinline__ void dn_in_vec_entry(const Qw4DnInParams& p) {
  __shared__ q4k::DnInVecSharedShape<kCoalesced && kWide ? 8 : q4k::kDnVecKeyHeads,
                                    kCoalesced ? 144 : 128, kCoalesced ? 17 : 16> sh;
  const uint32_t prep = kCoalesced ? p.prep.positions * (kWide ? 2 : 4)
                                    : q4k::dn_in_vec_prep_blocks(p);
  if (blockIdx.x < prep) {
    if constexpr (kCoalesced) {
      if constexpr (kWide) {
        q4k::dn_in_coalesced_block<kFast, 8, 4>(p, blockIdx.x, ds::Par{}, sh);
      } else {
        q4k::dn_in_coalesced_block<kFast, 4>(p, blockIdx.x, ds::Par{}, sh);
      }
    } else {
      q4k::dn_in_vec_block<kFast>(p, blockIdx.x, ds::Par{}, sh);
    }
  } else if (kCoalesced) {
    const uint32_t b = blockIdx.x - prep;
    if (b < p.conv.g.items) {
      q4k::dn_copy_item_vec(p.conv.g, p.conv.half, p.conv.stride, p.conv.staged,
                            b, p.status, ds::Par{});
    } else {
      q4k::dn_in_gate_copy(p, b - p.conv.g.items, ds::Par{});
    }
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

// The vector input remains available for bytewise device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_in_vec_reference(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<false, false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec_reference, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_in_vec_fast_reference(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<true, false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec_fast_reference, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

// Four independent channels share each thread's outstanding source loads.
extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads, 4)
    eidola_qwen4_dn_in_vec_wide(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<false, true, true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec_wide, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

// Four independent channels share each thread's outstanding source loads.
extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads, 4)
    eidola_qwen4_dn_in_vec_wide_fast(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  dn_in_vec_entry<true, true, true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in_vec_wide_fast, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

// The fixed-width norm pads shared rows and keeps the general form's reduction.
template <bool kFast, uint32_t kHeads>
__device__ __forceinline__ void dn_out_model_entry(const Qw4DnOutParams& p) {
  __shared__ q4k::DnOutModelShared<kHeads> sh;
  const uint32_t copies = q4k::dn_out_copy_blocks(p);
  if (blockIdx.x < copies) {
    q4k::dn_out_vec_copy(p, blockIdx.x, ds::Par{});
    return;
  }
  q4k::dn_out_model_norm<kFast>(p, blockIdx.x - copies, ds::Par{}, sh);
}

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_model(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_model_entry<false, 8>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_model, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_model_fast(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_model_entry<true, 8>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_model_fast, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_wide(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_model_entry<false, 16>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_wide, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kDnVecThreads)
    eidola_qwen4_dn_out_wide_fast(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  dn_out_model_entry<true, 16>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out_wide_fast, q4k::kDnVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));
