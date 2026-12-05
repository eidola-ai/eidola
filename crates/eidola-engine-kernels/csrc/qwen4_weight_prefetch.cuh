// Qwen4's builds of the dense BF16 GEMMs (`cutlass_pdl`: launched as
// programmatic dependent launches, each grid waiting on the grids before it)
// start reading their weights before that wait. One thread of each CTA asks
// the TMA unit to prefetch, into the cache, every 64-column tile of K of the
// CTA's 128 weight rows (CUTLASS's B, `[N, K]` for each range of K; in the
// swapped instances its A, `[M, K]`), then the kernel runs as CUTLASS wrote it: its producer waits on the grids before it,
// and its own loads read the weight from the cache when the prefetch was
// early enough, from memory when it was not.
//
// The weight is written once, at load, and by no kernel, so reading it early
// reads the bytes the kernel's loads read; the prefetch writes nothing the
// kernel reads (it fills only the cache), and what the kernel computes does
// not change. The activations, which the grids before it write, are read
// only by CUTLASS's loads, after the wait.
//
// The CTA's weight rows follow the host's grid (`mimo/gemm.rs`): CUTLASS's
// tile scheduler rasterizes along N when there are no more N tiles than M
// tiles (and the M tiles fit the grid's Y limit), else along M, so the CTA's
// N tile is `blockIdx.x` or `blockIdx.y` and its M tile the other, its range
// of K `blockIdx.z`; the weight descriptor's coordinates are (K, row, range). A grid of another shape
// prefetches nothing. The plain builds (no grid-dependency control) are
// unchanged: the prefetch compiles only with `CUTLASS_ENABLE_GDC_FOR_SM100`.

#pragma once

#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>

namespace q4w {

// Which of CUTLASS's operands is the weight.
enum class Weight { A, B };

template <class Kernel, Weight W = Weight::B>
__device__ __forceinline__ void prefetch_weight(typename Kernel::Params const& params) {
#if defined(CUTLASS_ENABLE_GDC_FOR_SM100)
  using TileShape = typename Kernel::TileShape;
  constexpr int kTileM = cute::size<0>(TileShape{});
  constexpr int kTileN = cute::size<1>(TileShape{});
  constexpr int kTileK = cute::size<2>(TileShape{});
  // The host's weight descriptor boxes 64 columns of K by 128 rows (`mimo/gemm.rs`).
  static_assert((W == Weight::B ? kTileN : kTileM) == 128 && kTileK == 64,
                "the descriptor's box");
  if (threadIdx.x != 0) {
    return;
  }
  const int m = cute::get<0>(params.problem_shape);
  const int n = cute::get<1>(params.problem_shape);
  const int k = cute::get<2>(params.problem_shape);
  const int tiles_m = (m + kTileM - 1) / kTileM;
  const int tiles_n = (n + kTileN - 1) / kTileN;
  const bool along_n = tiles_n <= tiles_m && tiles_m <= 0xffff;
  if (gridDim.x != uint32_t(along_n ? tiles_n : tiles_m) ||
      gridDim.y != uint32_t(along_n ? tiles_m : tiles_n)) {
    return;
  }
  const int tile_n = int(along_n ? blockIdx.x : blockIdx.y);
  const int tile_m = int(along_n ? blockIdx.y : blockIdx.x);
  const int row0 = W == Weight::B ? tile_n * kTileN : tile_m * kTileM;
  const int range = int(blockIdx.z);
  void const* desc = W == Weight::B ? params.mainloop.tma_load_b.get_tma_descriptor()
                                    : params.mainloop.tma_load_a.get_tma_descriptor();
  for (int k0 = 0; k0 < k; k0 += kTileK) {
    cute::SM90_TMA_LOAD_3D::PREFETCH::copy(desc, k0, row0, range);
  }
#else
  (void)params;
#endif
}

}  // namespace q4w
