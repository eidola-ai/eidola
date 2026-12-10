// The Qwen4 fast profile's sampler (`qwen4_sample.cuh`): f32 arithmetic in a
// fixed order, a block a row, so a row's token is the same whatever else its
// launch holds. Every other architecture's sampler, and Qwen4's exact
// profile, keep the shared samplers (`sampling.cu`, `qwen_sampling.cu`).
//
// - `eidola_qwen4_sample`: two sets of rows, a block of `q4s::kThreads` a
//   row, the first set's rows first.
// - `eidola_qwen4_sample_decide`: a thread a sequence, after
//   `eidola_qwen4_sample` drew its target rows.

#include "eidola_kernel.cuh"
#include "qwen4_pdl.cuh"
#include "qwen4_sample.cuh"

extern "C" __global__ void __launch_bounds__(q4s::kThreads, 2)
    eidola_qwen4_sample(const __grid_constant__ Qw4SampleParams p) {
  q4k::pdl_enter();
  __shared__ q4s::SampleShared sh;
  q4s::sample_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_sample, q4s::kThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SampleParams));

extern "C" __global__ void __launch_bounds__(q4s::kDecideThreads)
    eidola_qwen4_sample_decide(const __grid_constant__ Qw4SampleDecideParams p) {
  q4k::pdl_enter();
  q4s::decide_thread(p, blockIdx.x * blockDim.x + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_sample_decide, q4s::kDecideThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SampleDecideParams));
