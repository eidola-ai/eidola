// The device check of the logistic functions' f32 path (`sigmoid_r`, `silu_r`
// and `mul_sigmoid_r` in `qwen4_ops.cuh`): each against the f64 function, over
// every input it takes, on the device that runs the fast profile. The executor
// sweeps all three before the fast profile serves, and refuses to open it if
// any input differs (`crates/eidola-engine-cuda/src/qwen4/fn_probe.rs`).
//
// Built like the images it checks (no contraction), so the f64 functions here
// are the exact profile's. A sweep's f32 result is the kernels' expression with
// the guard a parameter: `kFnGuard` in the executor's sweep, others in the
// check's own test.
//
// Grids (x), blocks of 256:
//
// - `eidola_qwen4_fn_probe_table`: 256, a thread a BF16 value: `ds::sigmoid32`
//   of it into `table`.
// - `eidola_qwen4_fn_probe_unary`: 256, a thread a BF16 `x`.
// - `eidola_qwen4_fn_probe_gate`: 65536, a block a BF16 `n`, each thread 256
//   of the `z`. The f64 gate is `mul_sigmoid_exact`, the exact profile's
//   arithmetic, with its `σ(z)` read from `sigma` (`ds::sigmoid32` of `z`,
//   which depends on `z` alone).

#include "eidola_kernel.cuh"
#include "qwen4_ops.cuh"

namespace {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kNone = 0xffffffffu;

// The sweep's guard: the kernels' `kFnGuard` for 0xffffffff, else `p.guard`.
__device__ __forceinline__ uint32_t guard_of(const Qw4FnProbeParams& p) {
  return p.guard == kNone ? q4k::kFnGuard : p.guard;
}

// Counts one input's outcome: `fast` the f32 path's BF16 (or none where the
// f64 function decides), `exact` the f64 function's.
__device__ __forceinline__ void tally(const Qw4FnProbeParams& p, uint32_t input, bool kept,
                                      float fast, float exact, uint32_t& misses,
                                      uint32_t& first, uint32_t& f64) {
  uint16_t got = q4k::store(kept ? fast : exact);
  if (input == p.poison) got ^= 1u;
  if (!kept) ++f64;
  if (got != q4k::store(exact)) {
    ++misses;
    first = min(first, input);
  }
}

__device__ __forceinline__ void publish(const Qw4FnProbeParams& p, uint32_t misses,
                                        uint32_t first, uint32_t f64) {
  if (misses != 0) {
    atomicAdd(&p.out[0], misses);
    atomicMin(&p.out[1], first);
  }
  if (f64 != 0) atomicAdd(&p.out[2], f64);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_fn_probe_table(const __grid_constant__ Qw4FnProbeParams p) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i < 65536u) p.table[i] = ds::sigmoid32(ds::bf16_value(static_cast<uint16_t>(i)));
}
EIDOLA_KERNEL_META(eidola_qwen4_fn_probe_table, kThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4FnProbeParams));

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_fn_probe_unary(const __grid_constant__ Qw4FnProbeParams p) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i >= 65536u || p.fn > QW4_FN_SILU) return;
  const float x = ds::bf16_value(static_cast<uint16_t>(i));
  float fast = 0.0f, exact;
  bool kept;
  if (p.fn == QW4_FN_SIGMOID) {
    kept = q4k::sigmoid_f32(x, guard_of(p), fast);
    exact = q4k::sigmoid_r<false>(x);
  } else {
    kept = q4k::silu_f32(x, guard_of(p), fast);
    exact = q4k::silu_r<false>(x);
  }
  uint32_t misses = 0, first = kNone, f64 = 0;
  tally(p, i, kept, fast, exact, misses, first, f64);
  publish(p, misses, first, f64);
}
EIDOLA_KERNEL_META(eidola_qwen4_fn_probe_unary, kThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4FnProbeParams));

extern "C" __global__ void __launch_bounds__(kThreads)
    eidola_qwen4_fn_probe_gate(const __grid_constant__ Qw4FnProbeParams p) {
  const uint32_t nb = blockIdx.x;
  if (nb >= 65536u) return;
  const float n = ds::bf16_value(static_cast<uint16_t>(nb));
  const uint32_t guard = guard_of(p);
  uint32_t misses = 0, first = kNone, f64 = 0;
  for (uint32_t zb = threadIdx.x; zb < 65536u; zb += kThreads) {
    const float z = ds::bf16_value(static_cast<uint16_t>(zb));
    float fast = 0.0f;
    const bool kept = q4k::mul_sigmoid_f32(n, z, guard, fast);
    const float exact = q4k::mul_sigmoid_exact(n, p.sigma[zb]);
    tally(p, (nb << 16) | zb, kept, fast, exact, misses, first, f64);
  }
  publish(p, misses, first, f64);
}
EIDOLA_KERNEL_META(eidola_qwen4_fn_probe_gate, kThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4FnProbeParams));
