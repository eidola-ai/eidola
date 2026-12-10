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
// - `eidola_qwen4_ngram_gather`, `eidola_qwen4_ngram_inject`:
//   (⌈width / 256⌉, rows), a thread an element.
// - `eidola_qwen4_mix_act`: ⌈rows · (rank + inject) / 256⌉, flattened
//   elements; the retained entry uses (⌈width / 256⌉, rows).
// - `eidola_qwen4_mix_out`: (⌈hidden / 1024⌉, rows), four elements a thread.
// - `eidola_qwen4_ngram_gate`, `eidola_qwen4_mix_in`: (streams, rows), a block
//   a stream of a row.
// - `eidola_qwen4_mix_in_rows`: ⌈rows · streams / 8⌉, a half-warp a (row,
//   stream) numbered row by row: `eidola_qwen4_mix_in`'s bits, the form for
//   many rows.
// - `eidola_qwen4_mix_in_vec`: rows, a block of 256 a row, all its streams,
//   eight elements a thread: `eidola_qwen4_mix_in`'s bits.
// - `eidola_qwen4_dn_norm`: ⌈rows · v_heads / 4⌉, a warp a (row, head)
//   numbered row by row.
// - `eidola_qwen4_dn_widen`: ⌈heads / 128⌉, a thread a head.
//
// The `_fast` entries are their namesakes with the logistic functions' f32
// path (`sigmoid_r` in `qwen4_ops.cuh`), for the fast profile.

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
  q4k::ngram_inject_thread<false>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_ngram_inject, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4NgramInjectParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_ngram_inject_fast(const __grid_constant__ Qw4NgramInjectParams p) {
  q4k::pdl_enter();
  q4k::ngram_inject_thread<true>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_ngram_inject_fast, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4NgramInjectParams));

extern "C" __global__ void __launch_bounds__(q4k::kUnitThreads)
    eidola_qwen4_mix_in(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::MixInShared sh;
  q4k::mix_in_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in, q4k::kUnitThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_mix_in_rows(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::MixInRowsShared sh[q4k::kBlockThreads / q4k::kWarp][2];
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item0 = static_cast<uint64_t>(blockIdx.x) * q4k::kMixRowsItems + 2 * w;
  // Uniform across the warp: its first item.
  if (item0 >= static_cast<uint64_t>(p.rows) * p.streams) return;
  q4k::mix_in_rows(p, item0, qwk::WarpPar{}, sh[w]);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in_rows, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

extern "C" __global__ void __launch_bounds__(q4k::kVecThreads)
    eidola_qwen4_mix_in_vec(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::VecShared sh;
  q4k::mix_in_vec<true>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in_vec, q4k::kVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_act(const __grid_constant__ Qw4MixActParams p) {
  q4k::pdl_enter();
  q4k::mix_act_flat_thread<false>(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_act, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixActParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_act_fast(const __grid_constant__ Qw4MixActParams p) {
  q4k::pdl_enter();
  q4k::mix_act_flat_thread<true>(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_act_fast, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixActParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_out(const __grid_constant__ Qw4MixOutParams p) {
  q4k::pdl_enter();
  q4k::mix_out_vec_thread<false, 4, 4>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_out, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixOutParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_out_fast(const __grid_constant__ Qw4MixOutParams p) {
  q4k::pdl_enter();
  q4k::mix_out_vec_thread<true, 4, 4>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_out_fast, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixOutParams));

// A warp a (row, head), four a CTA, numbered row by row.
template <bool kFast>
__device__ __forceinline__ void dn_norm_entry(const QwDnNormParams& p) {
  __shared__ qwk::DnNormShared sh[qwk::kDnNormItems];
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * qwk::kDnNormItems + w;
  // Uniform across the warp: the head is the warp's.
  if (item >= static_cast<uint64_t>(p.rows) * p.v_heads) return;
  q4k::dn_norm_item<kFast>(p, static_cast<uint32_t>(item / p.v_heads),
                           static_cast<uint32_t>(item % p.v_heads), qwk::WarpPar{}, sh[w]);
}

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_norm(const __grid_constant__ QwDnNormParams p) {
  q4k::pdl_enter();
  dn_norm_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_norm, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnNormParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_norm_fast(const __grid_constant__ QwDnNormParams p) {
  q4k::pdl_enter();
  dn_norm_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_norm_fast, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(QwDnNormParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_dn_widen(const __grid_constant__ Qw4DnWidenParams p) {
  q4k::pdl_enter();
  q4k::dn_widen_thread(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_widen, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4DnWidenParams));

// The per-thread factor form is retained for bytewise device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kVecThreads)
    eidola_qwen4_mix_in_vec_reference(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::VecShared sh;
  q4k::mix_in_vec(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in_vec_reference, q4k::kVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

// One element per thread, retained for bytewise device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_out_reference(const __grid_constant__ Qw4MixOutParams p) {
  q4k::pdl_enter();
  q4k::mix_out_thread<false>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_out_reference, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixOutParams));

// One element per thread, retained for bytewise device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_out_fast_reference(const __grid_constant__ Qw4MixOutParams p) {
  q4k::pdl_enter();
  q4k::mix_out_thread<true>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_out_fast_reference, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixOutParams));

// The released row geometry uses half-sized blocks and shared rows.
extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_mix_in_model(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::VecSharedShape<2048> sh;
  q4k::mix_in_vec<true, 2048, 4, 256>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in_model, 256, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

// Smaller blocks increase the resident row count for large batches.
extern "C" __global__ void __launch_bounds__(128)
    eidola_qwen4_mix_in_model_large(const __grid_constant__ Qw4MixInParams p) {
  q4k::pdl_enter();
  __shared__ q4k::VecSharedShape<2048> sh;
  q4k::mix_in_vec<true, 2048, 4, 128>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_in_model_large, 128, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixInParams));

// The per-row activation grid, retained for device bit comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_act_reference(const __grid_constant__ Qw4MixActParams p) {
  q4k::pdl_enter();
  q4k::mix_act_thread<false>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_act_reference, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixActParams));

// The per-row activation grid, retained for device bit comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_mix_act_fast_reference(const __grid_constant__ Qw4MixActParams p) {
  q4k::pdl_enter();
  q4k::mix_act_thread<true>(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_mix_act_fast_reference, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MixActParams));
