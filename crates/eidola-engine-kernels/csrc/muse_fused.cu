// The Muse Glimmer 1.5 kernels for many rows: the quantiser of the MLP's two inputs and the
// joined norms, each its body in `muse_fused.cuh` placed on a grid. Built without
// contraction: the fused multiply-adds are the ones the source writes, and those of
// ptxas's expansions of a division and a root.

#include "eidola_kernel.cuh"
#include "muse_fused.cuh"

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_quant(const __grid_constant__ MuQuantParams p) {
  muk::quant_thread_fused(p, blockIdx.x * muk::kThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_quant, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuQuantParams));

// One row a block, or two: the grid says which.
extern "C" __global__ void __launch_bounds__(muk::kNormsThreads)
    eidola_muse_norms(const __grid_constant__ MuNormsParams p) {
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t per = (p.rows + gridDim.x - 1) / gridDim.x;
  muk::norms_rows(p, blockIdx.x, per, ds::Par{}, *reinterpret_cast<muk::NormsRows*>(smem));
}
EIDOLA_KERNEL_META(eidola_muse_norms, muk::kNormsThreads, 1, 1, sizeof(muk::NormsRows), 1, 1, 1,
                   sizeof(MuNormsParams));
