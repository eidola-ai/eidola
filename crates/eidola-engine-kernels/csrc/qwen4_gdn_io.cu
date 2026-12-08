#include "eidola_kernel.cuh"
#include "qwen4_gdn_io.cuh"

// Ordinary stream-ordered launches: packing waits for prep, and publication
// waits for all four stages of the chunked forward.
extern "C" __global__ void __launch_bounds__(256)
eidola_qwen4_gdn_pack(const __grid_constant__ Qw4GdnIoParams p) {
  q4g::pack(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_pack, 256, 1, 1, 0, 1, 1, 1, sizeof(Qw4GdnIoParams));

extern "C" __global__ void __launch_bounds__(256)
eidola_qwen4_gdn_unpack(const __grid_constant__ Qw4GdnIoParams p) {
  q4g::unpack(p, blockIdx.x, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_unpack, 256, 1, 1, 0, 1, 1, 1, sizeof(Qw4GdnIoParams));
