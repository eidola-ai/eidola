// Programmatic dependent launch for the Qwen4 kernels. `eidola-engine-cuda`
// launches every entry of the qwen4_ops, qwen4_moe and qwen4_index images with
// the programmatic stream serialisation attribute, so its blocks may be
// scheduled while the kernel before it on the stream is still running. Each
// entry therefore calls `pdl_enter()` before anything else: it waits until
// every grid it depends on has completed and its writes are visible
// (`griddepcontrol.wait`), then lets the kernel after it be scheduled
// (`griddepcontrol.launch_dependents`), which waits in its turn. What a kernel
// computes is unchanged; only when its blocks start moves, so launch latency
// overlaps the predecessor's tail. Under a launch without the attribute both
// instructions do nothing. The kernels Qwen4 shares with Qwen3.8 neither wait
// nor are launched so.
#pragma once

namespace q4k {

__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace q4k
