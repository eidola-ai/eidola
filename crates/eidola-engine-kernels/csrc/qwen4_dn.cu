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

#include "eidola_kernel.cuh"
#include "qwen4_dn.cuh"
#include "qwen4_pdl.cuh"

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_in(const __grid_constant__ Qw4DnInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::DnInShared sh;
  const uint32_t prep = q4k::dn_in_prep_blocks(p);
  if (blockIdx.x < prep) {
    q4k::dn_in_block(p, blockIdx.x / p.prep.k_heads, blockIdx.x % p.prep.k_heads, ds::Par{}, sh);
  } else {
    q4k::dn_in_copy(p, blockIdx.x - prep, ds::Par{});
  }
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_in, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnInParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_out(const __grid_constant__ Qw4DnOutParams p) {
  q4k::pdl_enter();
  __shared__ qwk::DnNormShared sh[qwk::kDnNormItems];
  const uint32_t copies = q4k::dn_out_copy_blocks(p);
  if (blockIdx.x < copies) {
    q4k::dn_out_copy(p, blockIdx.x, ds::Par{});
    return;
  }
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x - copies) * qwk::kDnNormItems + w;
  q4k::dn_out_norm(p, item, qwk::WarpPar{}, sh[w]);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_out, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnOutParams));
