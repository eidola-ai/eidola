// The Qwen4 executor's kernels for the hashed n-gram injection, the residual
// mixer and the DeltaNet's sigmoid-gated norm and gate parameters. Each entry
// is its body in `qwen4_ops.cuh` placed on a grid. Several divide or take a
// square root, so the fused multiply-adds in this image's SASS are ptxas's
// expansions of those; its PTX holds none (`tests/manifest.rs`).
//
// Every entry first waits on the grids before it and then releases the
// kernel after it (`qwen4_pdl.cuh`): the images are launched with
// programmatic dependent launch.
//
// Grids (x, y):
//
// - `eidola_qwen4_ngram_gather`, `eidola_qwen4_ngram_inject`,
//   `eidola_qwen4_mix_act`, `eidola_qwen4_mix_out`: (⌈width / 256⌉, rows), a
//   thread an element.
// - `eidola_qwen4_ngram_gate`, `eidola_qwen4_mix_in`: (streams, rows), a block
//   a stream of a row.
// - `eidola_qwen4_dn_norm`: ⌈rows · v_heads / 4⌉, a warp a (row, head)
//   numbered row by row.
// - `eidola_qwen4_dn_widen`: ⌈heads / 128⌉, a thread a head.

#include "eidola_kernel.cuh"
#include "qwen4_pdl.cuh"
#include "qwen4_ops.cuh"

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_ngram_gather(const __grid_constant__ Qw4NgramGatherParams p) {
  q4k::pdl_enter();
  q4k::ngram_gather_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_ngram_gather, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4NgramGatherParams));

extern "C" __global__ void __launch_bounds__(q4k::kUnitThreads)
    eidola_qwen4_ngram_gate(const __grid_constant__ Qw4NgramGateParams p) {
  q4k::pdl_enter();
  __shared__ q4k::NgramGateShared sh;
  q4k::ngram_gate_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_ngram_gate, q4k::kUnitThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4NgramGateParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_ngram_inject(const __grid_constant__ Qw4NgramInjectParams p) {
  q4k::pdl_enter();
  q4k::ngram_inject_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_ngram_inject, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4NgramInjectParams));

extern "C" __global__ void __launch_bounds__(q4k::kUnitThreads)
    eidola_qwen4_mix_in(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::MixInShared sh;
  q4k::mix_in_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in, q4k::kUnitThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_act(const __grid_constant__ Qw4MixActParams p) {
  q4k::pdl_enter();
  q4k::mix_act_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_act, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixActParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_out(const __grid_constant__ Qw4MixOutParams p) {
  q4k::pdl_enter();
  q4k::mix_out_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_out, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixOutParams));

// A warp a (row, head), four a CTA, numbered row by row.
extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_norm(const __grid_constant__ QwDnNormParams p) {
  q4k::pdl_enter();
  __shared__ qwk::DnNormShared sh[qwk::kDnNormItems];
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * qwk::kDnNormItems + w;
  // Uniform across the warp: the head is the warp's.
  if (item >= static_cast<uint64_t>(p.rows) * p.v_heads) return;
  q4k::dn_norm_item(p, static_cast<uint32_t>(item / p.v_heads),
                    static_cast<uint32_t>(item % p.v_heads), qwk::WarpPar{}, sh[w]);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_norm, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnNormParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_widen(const __grid_constant__ Qw4DnWidenParams p) {
  q4k::pdl_enter();
  q4k::dn_widen_thread(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_widen, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnWidenParams));
