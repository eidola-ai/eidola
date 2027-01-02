// The Muse Glimmer 1.5 kernels that divide or take a square root: the gates,
// the query and key heads, the exact attention, the logits' soft cap and the
// seeded path. Each is its body in `muse_ops.cuh` placed on a grid. (The
// quantiser and the joined norms are `muse_fused.cu`'s.) The fused multiply-adds
// in this image's SASS are ptxas's expansions of those divisions and roots; its
// PTX holds none (`tests/manifest.rs`).

#include "eidola_kernel.cuh"
#include "muse_ops.cuh"

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_gate(const __grid_constant__ MuGateParams p) {
  muk::gate_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_gate, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuGateParams));

// A head a warp, eight a block, numbered row by row.
extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_heads(const __grid_constant__ MuHeadsParams p) {
  __shared__ muk::HeadShared sh[muk::kHeadWarps];
  const uint32_t w = threadIdx.x / qwk::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * muk::kHeadWarps + w;
  // Uniform across the warp: the head is the warp's.
  if (item >= static_cast<uint64_t>(p.rows) * p.heads) return;
  muk::head_item(p, static_cast<uint32_t>(item / p.heads), static_cast<uint32_t>(item % p.heads),
                 qwk::WarpPar{}, sh[w]);
}
EIDOLA_KERNEL_META(eidola_muse_heads, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuHeadsParams));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_cap(const __grid_constant__ MuCapParams p) {
  muk::cap_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_cap, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuCapParams));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_path(const __grid_constant__ MuPathParams p) {
  muk::path_thread(p, blockIdx.x * muk::kThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_path, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuPathParams));

// A query head a block, its row's heads over x.
extern "C" __global__ void __launch_bounds__(qwk::kElementThreads)
    eidola_muse_attn(const __grid_constant__ MuAttnParams p) {
  __shared__ qwk::AttnShared sh;
  muk::attn_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_muse_attn, qwk::kElementThreads, 1, 1, 0, 1, 1, 1, sizeof(MuAttnParams));
