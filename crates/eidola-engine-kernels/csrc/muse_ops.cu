// The Muse Glimmer 1.5 kernels that neither divide nor take a square root: the
// drafter's convolution, its candidates, the selector's scores, and the
// reference products. Each is its body in `muse_ops.cuh` placed on a grid; the
// kernels that divide are `muse_ops_div.cu`.

#include "eidola_kernel.cuh"
#include "muse_ops.cuh"

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_conv(const __grid_constant__ MuConvParams p) {
  muk::conv_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_conv, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuConvParams));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_top(const __grid_constant__ MuTopParams p) {
  __shared__ muk::TopShared sh;
  muk::top_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_muse_top, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuTopParams));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_scores(const __grid_constant__ MuScoresParams p) {
  muk::scores_thread(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_scores, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuScoresParams));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_lin4(const __grid_constant__ MuLin4Params p) {
  muk::lin4_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_lin4, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuLin4Params));

extern "C" __global__ void __launch_bounds__(muk::kThreads)
    eidola_muse_lin16(const __grid_constant__ MuLin16Params p) {
  muk::lin16_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_muse_lin16, muk::kThreads, 1, 1, 0, 1, 1, 1, sizeof(MuLin16Params));
