// The Qwen4 fast profile's DeltaNet recurrence in chunks (`qwen4_dn_chunk.cuh`):
// block `x` owns run `x / slices` and value columns `32 · (x % slices) ..` of
// value head `y`, its slice of the state in shared memory across the run's
// chunks of 16 positions, the chunk's products on the tensor cores
// (`mma.sync` m16n8k8, TF32). One kernel serves a prefill, a decode, a draft
// check and a fold.
//
// Built without contraction: its fused multiply-adds are the ones
// `qwen4_dn_chunk.cuh` writes (`tests/manifest.rs`).

#include "eidola_kernel.cuh"
#include "qwen4_dn_chunk.cuh"
#include "qwen4_pdl.cuh"

namespace {

template <uint32_t kVariant>
__device__ __forceinline__ void chunk_entry(const Qw4DnChunkParams& p) {
  extern __shared__ __align__(16) unsigned char smem[];
  q4k::dn_chunk_block<kVariant>(p, blockIdx.x, blockIdx.y, ds::Par{},
                                *reinterpret_cast<q4k::ChunkShared*>(smem));
}

}  // namespace

// Three blocks a multiprocessor (their shared memory).
extern "C" __global__ void __launch_bounds__(q4k::kChunkThreads, 3)
    eidola_qwen4_dn_chunk(const __grid_constant__ Qw4DnChunkParams p) {
  q4k::pdl_enter();
  chunk_entry<q4k::kChunkForm>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_chunk, q4k::kChunkThreads, 1, 1, sizeof(q4k::ChunkShared), 1,
                   1, 1, sizeof(Qw4DnChunkParams));

// The recurrence with one TF32 product in place of each three: not the fast
// profile's arithmetic, for the device test's measurement alone.
extern "C" __global__ void __launch_bounds__(q4k::kChunkThreads, 3)
    eidola_qwen4_dn_chunk_tf32(const __grid_constant__ Qw4DnChunkParams p) {
  q4k::pdl_enter();
  chunk_entry<q4k::kChunkTf32>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_chunk_tf32, q4k::kChunkThreads, 1, 1,
                   sizeof(q4k::ChunkShared), 1, 1, 1, sizeof(Qw4DnChunkParams));

// The recurrence with each output stored unrounded: the fast profile's
// arithmetic, its outputs' f32 values, for the device test's bitwise
// comparisons alone.
extern "C" __global__ void __launch_bounds__(q4k::kChunkThreads, 3)
    eidola_qwen4_dn_chunk_raw(const __grid_constant__ Qw4DnChunkParams p) {
  q4k::pdl_enter();
  chunk_entry<q4k::kChunkForm | q4k::kChunkRaw>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_dn_chunk_raw, q4k::kChunkThreads, 1, 1, sizeof(q4k::ChunkShared),
                   1, 1, 1, sizeof(Qw4DnChunkParams));
