// The Qwen4 sparse-attention indexer's kernels: the raw keys into the X
// region, the group keys compressed from them, the group scores, and the
// selection of the groups a query reads; the page list of the keys a
// selection names, for FA2 and for the exact attention over them in place. Each entry is its body in
// `qwen4_index.cuh` placed on a grid. The compression divides and takes a
// square root and the scores divide, so the fused multiply-adds in this
// image's SASS are ptxas's expansions of those; its PTX holds none
// (`tests/manifest.rs`).
//
// Every entry first waits on the grids before it and then releases the
// kernel after it (`qwen4_pdl.cuh`): the images are launched with
// programmatic dependent launch.
//
// Grids (x, y):
//
// - `eidola_qwen4_index_raw`: (⌈dim / 128⌉, rows), a thread an element.
// - `eidola_qwen4_index_compress`: ⌈rows / 128⌉, a thread a row; launched
//   after `eidola_qwen4_index_raw` over the same rows.
// - `eidola_qwen4_index_score`: (blocks, rows), a block of 256 sixteen groups
//   at a time, 16 lanes a group, the row's groups strided over its blocks;
//   `eidola_qwen4_index_score_mispaired` the same with another lane tree, for
//   the device test.
// - `eidola_qwen4_index_score_groups`: (blocks, rows), a block of 256 a group
//   a thread, the row's groups strided over its blocks; the form for many
//   rows.
// - `eidola_qwen4_index_select`: rows, a block of 512 a row.
// - `eidola_qwen4_list_pages`: rows, a block of 128 a row; after
//   `eidola_qwen4_index_select`.
// - `eidola_qwen4_attend_pages`: (q_heads, rows), a block of 256 a query head
//   of a row; after `eidola_qwen4_list_pages`.

#include "eidola_kernel.cuh"
#include "qwen4_pdl.cuh"
#include "qwen4_index.cuh"

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_index_raw(const __grid_constant__ Qw4IndexKeyParams p) {
  q4k::pdl_enter();
  q4k::index_raw_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_raw, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexKeyParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_index_compress(const __grid_constant__ Qw4IndexKeyParams p) {
  q4k::pdl_enter();
  q4k::index_compress_thread(p, blockIdx.x * q4k::kBlockThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_compress, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexKeyParams));

// Three blocks a multiprocessor (at most 85 registers a thread).
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 3)
    eidola_qwen4_index_score(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreShared sh;
  q4k::index_score_block(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

// The scores with each group's lanes summed in the mispaired tree (`score_tree`):
// not the indexer's arithmetic, for the device test alone.
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 3)
    eidola_qwen4_index_score_mispaired(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreShared sh;
  q4k::index_score_block<true>(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score_mispaired, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

// `eidola_qwen4_index_score`'s bits, a thread a group: its form for many rows.
// Two blocks a multiprocessor (128 registers a thread).
extern "C" __global__ void __launch_bounds__(q4k::kScoreThreads, 2)
    eidola_qwen4_index_score_groups(const __grid_constant__ Qw4IndexScoreParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ScoreGroupsShared sh;
  q4k::index_score_groups_block(p, blockIdx.x, gridDim.x, blockIdx.y, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_score_groups, q4k::kScoreThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexScoreParams));

extern "C" __global__ void __launch_bounds__(q4k::kSelectThreads)
    eidola_qwen4_index_select(const __grid_constant__ Qw4IndexSelectParams p) {
  q4k::pdl_enter();
  __shared__ q4k::SelectShared sh;
  q4k::index_select_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_index_select, q4k::kSelectThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4IndexSelectParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_list_pages(const __grid_constant__ Qw4ListPagesParams p) {
  q4k::pdl_enter();
  __shared__ q4k::ListPagesShared sh;
  q4k::list_pages_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_list_pages, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4ListPagesParams));

extern "C" __global__ void __launch_bounds__(q4k::kElementThreads)
    eidola_qwen4_attend_pages(const __grid_constant__ Qw4AttendPagesParams p) {
  q4k::pdl_enter();
  __shared__ q4k::PagesAttnShared sh;
  q4k::attend_pages_block(p, blockIdx.y, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_attend_pages, q4k::kElementThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4AttendPagesParams));
