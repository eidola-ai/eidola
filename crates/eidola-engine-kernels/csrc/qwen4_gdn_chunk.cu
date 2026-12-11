// The Qwen4 fast profile's chunked Gated DeltaNet forward over prompt pieces
// (`qwen4_gdn_chunk.cuh`), one entry per value slice width: 128, 64 or 32
// columns of a value head a block. The body's tensor-core device here is
// tcgen05: K-major 128-byte swizzled BF16 operands in shared memory, f32
// accumulators in tensor memory, one elected thread of warp 0 issuing every
// MMA and committing them to the block's mbarrier, and every thread waiting
// on it.
//
// Built without contraction (the `exact` profile): its gates' exponentials
// and logarithms are the header's `+ − ×` polynomials, the same bits as the
// host check's.

#include "eidola_kernel.cuh"
#include "qwen4_gdn_chunk.cuh"
#include "qwen4_pdl.cuh"

namespace {

__device__ __forceinline__ uint32_t shared_at(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Every thread runs the phase for its own index, then meets the block.
struct BlockPar {
  template <class F>
  __device__ __forceinline__ void run(F&& f) const {
    f(threadIdx.x);
    __syncthreads();
  }
};

__device__ __forceinline__ bool elected() {
  uint32_t e = 0;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; @p mov.b32 %0, 1; }" : "+r"(e));
  return e != 0;
}

// A shared-memory matrix descriptor of a K-major 128-byte swizzled operand:
// 1,024 bytes between 8-row groups.
__device__ __forceinline__ uint64_t descriptor(const uint32_t* p) {
  return uint64_t((shared_at(p) >> 4) & 0x3fffu) | (uint64_t(1) << 16) | (uint64_t(64) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

struct Tcgen05 {
  const uint32_t* tmem = nullptr;
  uint32_t phase = 0;
  // Thread 0's cycle sums, in shared memory, when the launch asks for them.
  uint64_t* clocks = nullptr;
  uint64_t last = 0;

  __device__ __forceinline__ uint32_t at(uint32_t t, uint32_t col) const {
    return *tmem + ((32u * ((t / 32) % 4)) << 16) + col;
  }

  __device__ __forceinline__ void before_sync() const {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  __device__ __forceinline__ void after_sync() const {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  __device__ __forceinline__ void proxy_fence() const {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }

  template <class Par, class S>
  __device__ __forceinline__ void init(const Par& par, S& s, uint32_t cols) {
    tmem = &s.tmem;
    if (clocks != nullptr) clocks = s.clocks;
    par.run([&](uint32_t t) {
      if (clocks != nullptr && t < kGdnClockSlots) clocks[t] = 0;
      if (t < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                         shared_at(&s.tmem)),
                     "r"(cols)
                     : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
      }
      if (t == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(shared_at(&s.bar)) : "memory");
      before_sync();
    });
  }

  template <class Par, class S>
  __device__ __forceinline__ void finish(const Par& par, S& s, uint32_t cols) {
    (void)s;
    par.run([&](uint32_t t) {
      after_sync();
      if (t < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(*tmem), "r"(cols)
                     : "memory");
    });
  }

  __device__ __forceinline__ void ld16(uint32_t t, uint32_t col, float (&v)[16]) const {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
          "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
          "=f"(v[14]), "=f"(v[15])
        : "r"(at(t, col)));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  }

  __device__ __forceinline__ void st16(uint32_t t, uint32_t col, const float (&v)[16]) const {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
        "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(at(t, col)),
        "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
        "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]),
        "f"(v[15])
        : "memory");
  }

  __device__ __forceinline__ void st_done() const {
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  }

  // D[m][n] (+)= Σ_k A[m][k] B[n][k] over `kK` in steps of 16, A `kM` rows and
  // B `kN`, both K-major BF16; issued by warp 0.
  template <uint32_t kM, uint32_t kN, uint32_t kK>
  __device__ __forceinline__ void mma(uint32_t t, uint32_t col, const uint32_t* a,
                                      const uint32_t* b, bool accumulate) const {
    (void)t;
    constexpr uint32_t kInstr = (1u << 4) | (1u << 7) | (1u << 10) | ((kN / 8) << 17) |
                                ((kM / 16) << 24);
    const uint64_t da = descriptor(a), db = descriptor(b);
    const uint32_t dst = *tmem + col;
#pragma unroll
    for (uint32_t k = 0; k < kK; k += 16) {
      const uint64_t oa = gdnc::kword<kM>(0, k / 2) / 4, ob = gdnc::kword<kN>(0, k / 2) / 4;
      const uint32_t use = (accumulate || k != 0) ? 1u : 0u;
      if (elected())
        asm volatile(
            "{ .reg .pred c; setp.ne.u32 c, %4, 0; "
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, c; }" ::"r"(dst),
            "l"(da + oa), "l"(db + ob), "r"(kInstr), "r"(use)
            : "memory");
    }
  }

  __device__ __forceinline__ void commit(uint32_t t, uint64_t& bar) const {
    (void)t;
    if (elected())
      asm volatile(
          "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
              shared_at(&bar))
          : "memory");
  }

  __device__ __forceinline__ void wait(uint32_t t, uint64_t& bar) {
    (void)t;
    asm volatile(
        "{ .reg .pred ready; gdnc_wait: "
        "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; "
        "@!ready bra gdnc_wait; }" ::"r"(shared_at(&bar)),
        "r"(phase)
        : "memory");
    phase ^= 1;
    after_sync();
  }

  __device__ __forceinline__ void clock_start() {
    if (clocks != nullptr && threadIdx.x == 0) last = clock64();
  }
  __device__ __forceinline__ void clock_mark(uint32_t slot) {
    if (clocks != nullptr && threadIdx.x == 0) {
      const uint64_t now = clock64();
      clocks[slot] += now - last;
      last = now;
    }
  }
  __device__ __forceinline__ void clock_flush(uint64_t* out, uint32_t bx, uint32_t head) const {
    if (clocks != nullptr && threadIdx.x == 0) {
      uint64_t* row = out + (uint64_t(bx) * gdnc::kValueHeads + head) * kGdnClockSlots;
      for (uint32_t i = 0; i < kGdnClockSlots; ++i) row[i] = clocks[i];
    }
  }
};

// The body's view of a thread's next inputs: its own registers.
template <uint32_t kNv>
struct OwnFetch {
  gdnc::Fetch<kNv>* f;
  __device__ __forceinline__ gdnc::Fetch<kNv>& operator()(uint32_t) const { return *f; }
};

template <uint32_t kNv>
__device__ __forceinline__ void run(const Qw4GdnChunkParams& p) {
  extern __shared__ __align__(16) unsigned char memory[];
  const uint32_t address = shared_at(memory);
  auto& s = *reinterpret_cast<gdnc::Shared<kNv>*>(memory + ((1024u - (address & 1023u)) & 1023u));
  Tcgen05 tc;
  // Any non-null value: `init` points it at the block's sums.
  if (p.clocks != nullptr) tc.clocks = p.clocks;
  gdnc::Fetch<kNv> f;
  gdnc::chunk_body<kNv>(p, blockIdx.x, blockIdx.y, s, BlockPar{}, tc, OwnFetch<kNv>{&f});
}

}  // namespace

extern "C" __global__ void __launch_bounds__(gdnc::kThreads, 1)
    eidola_qwen4_gdn_chunk_v128(const __grid_constant__ Qw4GdnChunkParams p) {
  q4k::pdl_enter();
  run<128>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_chunk_v128, gdnc::kThreads, 1, 1,
                   sizeof(gdnc::Shared<128>) + 1024, 1, 1, 1, sizeof(Qw4GdnChunkParams));

extern "C" __global__ void __launch_bounds__(gdnc::kThreads, 1)
    eidola_qwen4_gdn_chunk_v64(const __grid_constant__ Qw4GdnChunkParams p) {
  q4k::pdl_enter();
  run<64>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_chunk_v64, gdnc::kThreads, 1, 1,
                   sizeof(gdnc::Shared<64>) + 1024, 1, 1, 1, sizeof(Qw4GdnChunkParams));

extern "C" __global__ void __launch_bounds__(gdnc::kThreads, 1)
    eidola_qwen4_gdn_chunk_v32(const __grid_constant__ Qw4GdnChunkParams p) {
  q4k::pdl_enter();
  run<32>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_gdn_chunk_v32, gdnc::kThreads, 1, 1,
                   sizeof(gdnc::Shared<32>) + 1024, 1, 1, 1, sizeof(Qw4GdnChunkParams));
