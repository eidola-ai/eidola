// Dev-only oracle for the host-side CUTLASS launch parameters.
//
// Status: a development tool, like the model crate's Python golden
// generators. It is never a build input and never part of the engine; nothing
// compiles it automatically. It is our own code (AGPL-3.0-only, as the rest of
// this crate; see REUSE.toml).
//
// What it checks: it includes the kernels crate's own CUTLASS translation units
// (csrc/cutlass_fp8_blockwise_gemm.cu, csrc/cutlass_bf16_gemm.cu,
// csrc/cutlass_fp8_blockwise_swap.cu, csrc/cutlass_fp8_blockwise_split.cu,
// csrc/cutlass_bf16_gemm_bf16out.cu, csrc/cutlass_fp8_blockwise_grouped.cu,
// csrc/cutlass_bf16_gemm_swap.cu, csrc/cutlass_nvfp4_gemm.cu), so its types
// are exactly the AOT kernels' types, and for a list of problem shapes and
// fixed fake device addresses runs CUTLASS's own host path
// (`GemmKernel::to_underlying_arguments`, `get_grid_shape`, `can_implement`,
// `get_workspace_size`). It prints, one JSON object per line: the `Params`
// bytes, a mask of the bytes CUTLASS defines, the grid, the workspace size,
// and every `cuTensorMapEncodeTiled` call it made. The Rust mirror in
// `src/cutlass/gemm.rs` must reproduce those bytes (`tests/mimo_cutlass_params.rs` compares
// against the committed output in `tests/data/cutlass_params.jsonl`).
//
// CUTLASS version: use a checkout of the revision the kernels crate pins
// (`crates/eidola-engine-kernels/nix/sources.nix`, `cutlass.rev`); any CUDA 13
// toolkit compiles it. Run it on a host with a GPU (descriptor encoding needs a
// context), and regenerate the data file whenever that pin or either GEMM
// instantiation changes:
//
//   git clone https://github.com/NVIDIA/cutlass && git -C cutlass checkout <cutlass.rev>
//   nvcc -std=c++17 -O1 --expt-relaxed-constexpr -arch=sm_100a -DNDEBUG -diag-suppress 20012 \
//     -Icutlass/include -Icutlass/tools/util/include -Icrates/eidola-engine-kernels/csrc \
//     crates/eidola-engine-cuda/oracle/cutlass_params.cu -lcuda -ldl -o cutlass-params
//   ./cutlass-params > crates/eidola-engine-cuda/tests/data/cutlass_params.jsonl
//   ./cutlass-params nvfp4 > crates/eidola-engine-cuda/tests/data/cutlass_nvfp4.jsonl
//
// The second run is the NVFP4 GEMM's alone: its Params, whose descriptors
// include the scales', and two operands stored by CuTe's own element writes,
// which `cutlass::nvfp4` must reproduce (`tests/muse_cutlass.rs`).
//
// Built with `-DEIDOLA_ORACLE_NO_DRIVER` (and without `-lcuda`) it runs on a
// host with no GPU and no driver, inside the kernel build's own toolchain
// (`nix-shell crates/eidola-engine-kernels/nix`): every encode call is still
// logged with its arguments, but the descriptor it returns is zeros, and each
// record says `"driver":false`. The Params bytes CUTLASS defines outside the
// descriptors are what a GPU host prints; the Rust test compares those, and
// on a GPU it encodes the logged descriptors itself. (The NVFP4 records'
// stand-in descriptors are all ones, which shows the bit CuTe clears after
// encoding one.)

#include <cuda.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

// Route CUTLASS's descriptor encoding through a logger that forwards to the
// driver.
static std::vector<std::string> g_encodes;
// What a descriptor encoded without a driver holds.
static int g_blank = 0;
CUresult oracle_encode(CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* addr,
                       const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                       const cuuint32_t* elem_strides, CUtensorMapInterleave interleave,
                       CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2,
                       CUtensorMapFloatOOBfill oob);
#define CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL 1
#define cuTensorMapEncodeTiled oracle_encode

#include "cutlass_bf16_gemm.cu"
#include "cutlass_fp8_blockwise_gemm.cu"
#include "cutlass_fp8_blockwise_swap.cu"
#include "cutlass_fp8_blockwise_split.cu"
#include "cutlass_bf16_gemm_bf16out.cu"
#include "cutlass_fp8_blockwise_grouped.cu"
#include "cutlass_bf16_gemm_swap.cu"
#include "cutlass_nvfp4_gemm.cu"

#undef cuTensorMapEncodeTiled

#include <cutlass/util/packed_stride.hpp>

CUresult oracle_encode(CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* addr,
                       const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                       const cuuint32_t* elem_strides, CUtensorMapInterleave interleave,
                       CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2,
                       CUtensorMapFloatOOBfill oob) {
  static char buf[1024];
  int n = snprintf(buf, sizeof buf, "{\"dtype\":%d,\"rank\":%u,\"addr\":%llu,\"dims\":[", (int)dtype,
                   rank, (unsigned long long)(uintptr_t)addr);
  for (cuuint32_t i = 0; i < rank; ++i)
    n += snprintf(buf + n, sizeof buf - n, "%s%llu", i ? "," : "", (unsigned long long)dims[i]);
  n += snprintf(buf + n, sizeof buf - n, "],\"strides\":[");
  for (cuuint32_t i = 0; i + 1 < rank; ++i)
    n += snprintf(buf + n, sizeof buf - n, "%s%llu", i ? "," : "", (unsigned long long)strides[i]);
  n += snprintf(buf + n, sizeof buf - n, "],\"box\":[");
  for (cuuint32_t i = 0; i < rank; ++i)
    n += snprintf(buf + n, sizeof buf - n, "%s%u", i ? "," : "", box[i]);
  n += snprintf(buf + n, sizeof buf - n, "],\"elem_strides\":[");
  for (cuuint32_t i = 0; i < rank; ++i)
    n += snprintf(buf + n, sizeof buf - n, "%s%u", i ? "," : "", elem_strides[i]);
  snprintf(buf + n, sizeof buf - n, "],\"interleave\":%d,\"swizzle\":%d,\"l2\":%d,\"oob\":%d}",
           (int)interleave, (int)swizzle, (int)l2, (int)oob);
  g_encodes.push_back(buf);
#if defined(EIDOLA_ORACLE_NO_DRIVER)
  memset(map, g_blank, sizeof *map);
  return CUDA_SUCCESS;
#else
  return cuTensorMapEncodeTiled(map, dtype, rank, addr, dims, strides, box, elem_strides, interleave,
                                swizzle, l2, oob);
#endif
}

template <class T>
static std::string hex(const T& v) {
  static const char* d = "0123456789abcdef";
  std::string s;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
  for (size_t i = 0; i < sizeof(T); ++i) {
    s += d[p[i] >> 4];
    s += d[p[i] & 15];
  }
  return s;
}

static std::string encodes() {
  std::string s = "[";
  for (size_t i = 0; i < g_encodes.size(); ++i) s += (i ? "," : "") + g_encodes[i];
  g_encodes.clear();
  return s + "]";
}

#if defined(EIDOLA_ORACLE_NO_DRIVER)
constexpr bool kDriver = false;
#else
constexpr bool kDriver = true;
#endif

constexpr uint64_t kA = 0x7f0000000000ull, kB = 0x7f1000000000ull, kD = 0x7f2000000000ull,
                   kSFA = 0x7f3000000000ull, kSFB = 0x7f4000000000ull;

// Padding inside Params is never written by CUTLASS, so its bytes are whatever
// the stack held. Params is built three times under different stack contents
// (plain, after scribbling a pattern, and deeper in the stack after scribbling
// another); bytes that agree in all three are the defined ones, and only
// those are compared.
__attribute__((noinline)) static void scribble(unsigned char v) {
  volatile unsigned char junk[1 << 16];
  for (size_t i = 0; i < sizeof junk; ++i) junk[i] = v;
}

// The workspace a kernel's Params point into (the grouped kernel's descriptor
// copies); the dense kernels take none.
static void* g_workspace = nullptr;

template <class Kernel>
__attribute__((noinline)) static typename Kernel::Params build(typename Kernel::Arguments const& args,
                                                               int depth) {
  volatile unsigned char pad[4096];
  pad[0] = static_cast<unsigned char>(depth);
  if (depth > 0) return build<Kernel>(args, depth - 1);
  (void)pad[0];
  return Kernel::to_underlying_arguments(args, g_workspace);
}

// Build Params into storage pre-filled with `fill` (guaranteed copy elision
// constructs the result in place, so bytes CUTLASS never writes keep the
// fill), after scribbling `scratch` over the stack below.
template <class Kernel>
static void build_into(unsigned char* storage, unsigned char fill, unsigned char scratch, int depth,
                       typename Kernel::Arguments const& args) {
  memset(storage, fill, sizeof(typename Kernel::Params));
  scribble(scratch);
  new (storage) typename Kernel::Params(build<Kernel>(args, depth));
}

// Extra members a grouped record leads with (its group count and the layout of
// its per-group arrays), and where its Params put each descriptor.
static std::string g_lead;
template <class Params>
static std::string (*g_descriptors)(Params const&) = nullptr;

template <class Kernel>
static void emit(const char* name, int m, int n, int k, double alpha,
                 typename Kernel::Arguments const& args, int splits = 1) {
  using Params = typename Kernel::Params;
  const size_t ws = Kernel::get_workspace_size(args);
  const bool ok = Kernel::can_implement(args);
  alignas(Params) static unsigned char s1[sizeof(Params)], s2[sizeof(Params)], s3[sizeof(Params)];
  build_into<Kernel>(s1, 0x00, 0x11, 0, args);
  const std::string enc = encodes();
  build_into<Kernel>(s2, 0xff, 0x5a, 0, args);
  build_into<Kernel>(s3, 0x77, 0xa5, 7, args);
  g_encodes.clear();
  Params const& params = *reinterpret_cast<Params const*>(s1);
  std::string mask;
  for (size_t i = 0; i < sizeof(Params); ++i) mask += (s1[i] == s2[i] && s1[i] == s3[i]) ? '1' : '0';
  const dim3 grid = Kernel::get_grid_shape(params);
  const char* base = reinterpret_cast<const char*>(&params);
  std::string lead = g_lead;
  if (g_descriptors<Params>) lead += g_descriptors<Params>(params);
  printf("{%s\"kernel\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"splits\":%d,\"alpha\":%.17g,"
         "\"can_implement\":%s,"
         "\"workspace\":%zu,\"grid\":[%u,%u,%u],\"params_bytes\":%zu,"
         "\"offsets\":{\"problem_shape\":%td,\"mainloop\":%td,\"epilogue\":%td,\"scheduler\":%td,"
         "\"hw_info\":%td,\"sizeof_mainloop\":%zu,\"sizeof_epilogue\":%zu,\"sizeof_scheduler\":%zu},"
         "\"params\":\"%s\",\"defined\":\"%s\",\"driver\":%s,\"encodes\":%s}\n",
         lead.c_str(), name, m, n, k, splits, alpha, ok ? "true" : "false", ws, grid.x, grid.y,
         grid.z, sizeof(params),
         reinterpret_cast<const char*>(&params.problem_shape) - base,
         reinterpret_cast<const char*>(&params.mainloop) - base,
         reinterpret_cast<const char*>(&params.epilogue) - base,
         reinterpret_cast<const char*>(&params.scheduler) - base,
         reinterpret_cast<const char*>(&params.hw_info) - base, sizeof(params.mainloop),
         sizeof(params.epilogue), sizeof(params.scheduler), hex(params).c_str(), mask.c_str(),
         kDriver ? "true" : "false", enc.c_str());
}

static int g_sm_count = 148;

static cutlass::KernelHardwareInfo hw() {
  cutlass::KernelHardwareInfo h;
  h.device_id = 0;
  h.sm_count = g_sm_count;
  return h;
}

static void fp8(int m, int n, int k) {
  using K = EidolaFp8BlockwiseGemm;
  using namespace eidola_fp8_blockwise;
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
  auto lsfa = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
  auto lsfb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<ElementA*>(kA), sa, reinterpret_cast<ElementB*>(kB), sb,
       reinterpret_cast<float*>(kSFA), lsfa, reinterpret_cast<float*>(kSFB), lsfb},
      {{}, nullptr, sc, reinterpret_cast<ElementD*>(kD), sd},
      hw()};
  emit<K>("fp8_blockwise", m, n, k, 1.0, args);
}

// The swapped FP8 GEMM, recorded in the executor's terms: `m` activation rows
// at kA with scales at kSFA, the weight `[n, k]` at kB with scales at kSFB.
// CUTLASS sees the transposed problem (n, m, k): its A is the weight, its B
// the activations, its D column-major.
template <class K, class ScaleConfig>
static void fp8_swap(const char* name, int m, int n, int k) {
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  using EA = typename K::ElementA;
  using EB = typename K::ElementB;
  using ED = typename K::ElementD;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(n, k, 1));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(m, k, 1));
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(n, m, 1));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(n, m, 1));
  auto lsfa = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(n, m, k, 1));
  auto lsfb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(n, m, k, 1));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {n, m, k, 1},
      {reinterpret_cast<EA*>(kB), sa, reinterpret_cast<EB*>(kA), sb,
       reinterpret_cast<float*>(kSFB), lsfa, reinterpret_cast<float*>(kSFA), lsfb},
      {{}, nullptr, sc, reinterpret_cast<ED*>(kD), sd},
      hw()};
  emit<K>(name, m, n, k, 1.0, args);
}

static void bf16(int m, int n, int k, float alpha) {
  using K = EidolaBf16Gemm;
  using namespace eidola_bf16_gemm;
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<ElementA*>(kA), sa, reinterpret_cast<ElementB*>(kB), sb},
      {{alpha, 0.0f}, nullptr, sc, reinterpret_cast<ElementD*>(kD), sd},
      hw()};
  emit<K>("bf16", m, n, k, alpha, args);
}

// The split FP8 GEMM (`cutlass_fp8_blockwise_split`), recorded in the
// executor's terms as `fp8_swap` is: `m` activation rows at kA (scales at
// kSFA), the weight `[n, k]` at kB (scales at kSFB), f32 partials at kD.
// CUTLASS's problem is one batch per split of K: K is `k / splits`, L is
// `splits`, each batch's A and B start `k / splits` elements further along
// the same rows (row stride `k`), its scales `k / (128 · splits)` blocks
// further on, and its output is the next `[m, n]` array.
template <class K, class ScaleConfig, bool Swapped>
static void fp8_split(const char* name, int m, int n, int k, int splits) {
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  using EA = typename K::ElementA;
  using EB = typename K::ElementB;
  using ED = typename K::ElementD;
  const int ks = k / splits;
  // CUTLASS's own (M, N): the weight's rows first when swapped.
  const int cm = Swapped ? n : m, cn = Swapped ? m : n;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(cm, ks, splits));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(cn, ks, splits));
  cute::get<0>(sa) = k;
  cute::get<2>(sa) = ks;
  cute::get<0>(sb) = k;
  cute::get<2>(sb) = ks;
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(cm, cn, splits));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(cm, cn, splits));
  auto lsfa = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(cm, cn, ks, splits));
  auto lsfb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(cm, cn, ks, splits));
  const uint64_t a = Swapped ? kB : kA, b = Swapped ? kA : kB;
  const uint64_t sfa = Swapped ? kSFB : kSFA, sfb = Swapped ? kSFA : kSFB;
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {cm, cn, ks, splits},
      {reinterpret_cast<EA*>(a), sa, reinterpret_cast<EB*>(b), sb, reinterpret_cast<float*>(sfa),
       lsfa, reinterpret_cast<float*>(sfb), lsfb},
      {{}, nullptr, sc, reinterpret_cast<ED*>(kD), sd},
      hw()};
  emit<K>(name, m, n, k, 1.0, args, splits);
}

// The dense BF16 GEMM with a BF16 result (`cutlass_bf16_gemm_bf16out`), as `bf16`.
static void bf16_out(int m, int n, int k, float alpha) {
  using K = EidolaBf16GemmBf16;
  using namespace eidola_bf16_gemm_bf16out;
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {reinterpret_cast<ElementA*>(kA), sa, reinterpret_cast<ElementB*>(kB), sb},
      {{alpha, 0.0f}, nullptr, sc, reinterpret_cast<ElementD*>(kD), sd},
      hw()};
  emit<K>("bf16_out", m, n, k, alpha, args);
}

// The dense f32 BF16 GEMM split over K as the split FP8 GEMM is: `k / splits`
// columns a batch (CUTLASS's L), each batch's A and B `k / splits` elements
// further along the same rows (row stride `k`), its output the next `[m, n]`.
static void bf16_split(int m, int n, int k, int splits) {
  using K = EidolaBf16Gemm;
  using namespace eidola_bf16_gemm;
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  const int ks = k / splits;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, ks, splits));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, ks, splits));
  cute::get<0>(sa) = k;
  cute::get<2>(sa) = ks;
  cute::get<0>(sb) = k;
  cute::get<2>(sb) = ks;
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, splits));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, splits));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, ks, splits},
      {reinterpret_cast<ElementA*>(kA), sa, reinterpret_cast<ElementB*>(kB), sb},
      {{1.0f, 0.0f}, nullptr, sc, reinterpret_cast<ElementD*>(kD), sd},
      hw()};
  emit<K>("bf16_split", m, n, k, 1.0, args, splits);
}

// The swapped BF16 GEMM (`cutlass_bf16_gemm_swap`), recorded in the executor's
// terms as `fp8_swap` is: `m` activation rows at kA, the weight `[n, k]` at kB.
// CUTLASS sees the transposed problem (n, m, k / splits) over `splits` batches,
// as `bf16_split` splits K: its A the weight, its B the activations, its D
// column-major.
template <class K>
static void bf16_swap(const char* name, int m, int n, int k, int splits, float alpha) {
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  using EA = typename K::ElementA;
  using EB = typename K::ElementB;
  using ED = typename K::ElementD;
  const int ks = k / splits;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(n, ks, splits));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(m, ks, splits));
  cute::get<0>(sa) = k;
  cute::get<2>(sa) = ks;
  cute::get<0>(sb) = k;
  cute::get<2>(sb) = ks;
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(n, m, splits));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(n, m, splits));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {n, m, ks, splits},
      {reinterpret_cast<EA*>(kB), sa, reinterpret_cast<EB*>(kA), sb},
      {{alpha, 0.0f}, nullptr, sc, reinterpret_cast<ED*>(kD), sd},
      hw()};
  emit<K>(name, m, n, k, alpha, args, splits);
}

// The grouped FP8 GEMM (`cutlass_fp8_blockwise_grouped`) over `groups`
// experts at `sm_count` SMs. Every per-group array (problem shapes, pointers,
// strides, scale layouts) is a device array, so the Params hold only their
// addresses (here inside one buffer at 0x7f5000000000), the group count, the
// workspace and the SM count; `n` and `k` name the case. The record leads with
// the group count, the SM count, each descriptor's offset in Params (A, B,
// their fallbacks, D), and one group's array entries as CUTLASS builds them
// for a group of `rows` rows (the weight `[n, k]`, the rows' activations,
// scales and output packed).
template <class Params>
static std::string grouped_descriptors(Params const& p) {
  const char* base = reinterpret_cast<const char*>(&p);
  auto off = [&](const void* d) { return reinterpret_cast<const char*>(d) - base; };
  char buf[256];
  snprintf(buf, sizeof buf, "\"descriptors\":[%td,%td,%td,%td,%td],",
           off(p.mainloop.tma_load_a.get_tma_descriptor()),
           off(p.mainloop.tma_load_b.get_tma_descriptor()),
           off(p.mainloop.tma_load_a_fallback.get_tma_descriptor()),
           off(p.mainloop.tma_load_b_fallback.get_tma_descriptor()),
           off(p.epilogue.tma_store_d.get_tma_descriptor()));
  return buf;
}

static void fp8_grouped(int groups, int n, int k, int rows, int sm_count) {
  using K = EidolaFp8Grouped32;
  using namespace eidola_fp8_blockwise_grouped;
  using Shape3 = typename ProblemShape::UnderlyingProblemShape;
  using StrideA = typename K::InternalStrideA;
  using StrideB = typename K::InternalStrideB;
  using StrideD = typename K::InternalStrideD;
  using StrideC = typename K::InternalStrideC;
  // The arrays lie in one buffer in this order, each starting 16-byte aligned
  // (the layout the host writes them in).
  const size_t sizes[] = {sizeof(Shape3),    sizeof(void*), sizeof(StrideA),   sizeof(void*),
                          sizeof(StrideB),   sizeof(void*), sizeof(LayoutSFA), sizeof(void*),
                          sizeof(LayoutSFB), sizeof(void*), sizeof(StrideD)};
  uint64_t at[11];
  uint64_t off = 0;
  for (int i = 0; i < 11; ++i) {
    at[i] = 0x7f5000000000ull + off;
    off = (off + sizes[i] * groups + 15) / 16 * 16;
  }
  const uint64_t kShapes = at[0], kPtrA = at[1], kStrA = at[2], kPtrB = at[3], kStrB = at[4],
                 kPtrSFA = at[5], kLaySFA = at[6], kPtrSFB = at[7], kLaySFB = at[8],
                 kPtrD = at[9], kStrD = at[10], kWork = 0x7e0000000000ull;
  g_sm_count = sm_count;
  typename K::Arguments args;
  args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
  args.problem_shape = {groups, reinterpret_cast<Shape3*>(kShapes), nullptr};
  args.mainloop.ptr_A = reinterpret_cast<ElementA const**>(kPtrA);
  args.mainloop.dA = reinterpret_cast<StrideA*>(kStrA);
  args.mainloop.ptr_B = reinterpret_cast<ElementB const**>(kPtrB);
  args.mainloop.dB = reinterpret_cast<StrideB*>(kStrB);
  args.mainloop.ptr_SFA = reinterpret_cast<float const**>(kPtrSFA);
  args.mainloop.layout_SFA = reinterpret_cast<LayoutSFA*>(kLaySFA);
  args.mainloop.ptr_SFB = reinterpret_cast<float const**>(kPtrSFB);
  args.mainloop.layout_SFB = reinterpret_cast<LayoutSFB*>(kLaySFB);
  args.epilogue.ptr_C = nullptr;
  args.epilogue.dC = reinterpret_cast<StrideC*>(0);
  args.epilogue.ptr_D = reinterpret_cast<ElementD**>(kPtrD);
  args.epilogue.dD = reinterpret_cast<StrideD*>(kStrD);
  args.hw_info = hw();

  const Shape3 shape = cute::make_shape(n, rows, k);
  const StrideA sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(n, k, 1));
  const StrideB sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(rows, k, 1));
  const StrideD sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(n, rows, 1));
  const LayoutSFA lsfa = ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(n, rows, k, 1));
  const LayoutSFB lsfb = ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(n, rows, k, 1));
  char buf[1024];
  snprintf(buf, sizeof buf,
           "\"groups\":%d,\"sm_count\":%d,\"group\":{\"rows\":%d,\"shape\":\"%s\","
           "\"stride_a\":\"%s\",\"stride_b\":\"%s\",\"stride_d\":\"%s\",\"layout_sfa\":\"%s\","
           "\"layout_sfb\":\"%s\"},",
           groups, sm_count, rows, hex(shape).c_str(), hex(sa).c_str(), hex(sb).c_str(),
           hex(sd).c_str(), hex(lsfa).c_str(), hex(lsfb).c_str());
  g_lead = buf;
  g_descriptors<typename K::Params> = grouped_descriptors<typename K::Params>;
  g_workspace = reinterpret_cast<void*>(kWork);
  emit<K>("fp8_grouped32", 0, n, k, 1.0, args);
  g_workspace = nullptr;
  g_descriptors<typename K::Params> = nullptr;
  g_lead.clear();
  g_sm_count = 148;
}

// The NVFP4 GEMM (`cutlass_nvfp4_gemm`), recorded in the executor's terms: `m`
// activation rows at kA (scales at kSFA), the weight `[n, k]` at kB (scales at
// kSFB). A swapped instance's A is the weight and its D column-major. The record
// leads with each descriptor's offset in Params: A, B, SFA, SFB, the four
// fallbacks, D.
using Nvfp4Scales = cutlass::detail::Sm1xxBlockScaledConfig<16>;

template <class Params>
static std::string nvfp4_descriptors(Params const& p) {
  const char* base = reinterpret_cast<const char*>(&p);
  auto off = [&](const void* d) { return reinterpret_cast<const char*>(d) - base; };
  auto const& l = p.mainloop;
  char buf[512];
  snprintf(buf, sizeof buf, "\"descriptors\":[%td,%td,%td,%td,%td,%td,%td,%td,%td],",
           off(l.tma_load_a.get_tma_descriptor()), off(l.tma_load_b.get_tma_descriptor()),
           off(l.tma_load_sfa.get_tma_descriptor()), off(l.tma_load_sfb.get_tma_descriptor()),
           off(l.tma_load_a_fallback.get_tma_descriptor()),
           off(l.tma_load_b_fallback.get_tma_descriptor()),
           off(l.tma_load_sfa_fallback.get_tma_descriptor()),
           off(l.tma_load_sfb_fallback.get_tma_descriptor()),
           off(p.epilogue.tma_store_d.get_tma_descriptor()));
  return buf;
}

template <class K, bool Swapped>
static void nvfp4(const char* name, int m, int n, int k, float alpha) {
  using StrideA = typename K::StrideA;
  using StrideB = typename K::StrideB;
  using StrideD = typename K::StrideD;
  using StrideC = typename K::StrideC;
  using Code = cutlass::float_e2m1_t;
  using Scale = cutlass::float_ue4m3_t;
  const int cm = Swapped ? n : m, cn = Swapped ? m : n;
  auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(cm, k, 1));
  auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(cn, k, 1));
  auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(cm, cn, 1));
  auto sc = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(cm, cn, 1));
  auto lsfa = Nvfp4Scales::tile_atom_to_shape_SFA(cute::make_shape(cm, cn, k, 1));
  auto lsfb = Nvfp4Scales::tile_atom_to_shape_SFB(cute::make_shape(cm, cn, k, 1));
  typename K::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {cm, cn, k, 1},
      {reinterpret_cast<Code*>(Swapped ? kB : kA), sa, reinterpret_cast<Code*>(Swapped ? kA : kB),
       sb, reinterpret_cast<Scale*>(Swapped ? kSFB : kSFA), lsfa,
       reinterpret_cast<Scale*>(Swapped ? kSFA : kSFB), lsfb},
      {{alpha, 0.0f}, nullptr, sc, reinterpret_cast<cutlass::bfloat16_t*>(kD), sd},
      hw()};
  g_descriptors<typename K::Params> = nvfp4_descriptors<typename K::Params>;
  emit<K>(name, m, n, k, alpha, args);
}

// One operand `[rows, k]` as CuTe's own element writes store it: code
// `(7 r + 3 j) % 16` at row r, column j, and the scale of block b of row r
// numbered `(r * (k / 16) + b) % 127`; bytes no element owns are 0xff.
static void nvfp4_storage(int rows, int k) {
  using Code = cutlass::float_e2m1_t;
  std::vector<unsigned char> codes(rows * k / 2, 0xff);
  auto codes_t = cute::make_tensor(
      cute::recast_ptr<Code>(reinterpret_cast<Code*>(codes.data())),
      cute::make_layout(cute::make_shape(rows, k), cute::make_stride(int64_t(k), cute::_1{})));
  auto layout = Nvfp4Scales::tile_atom_to_shape_SFA(cute::make_shape(rows, 1, k, 1));
  std::vector<unsigned char> scales(cute::size(cute::filter_zeros(layout)), 0xff);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < k; ++j) {
      codes_t(r, j) = cutlass::float_e2m1_t::bitcast((7 * r + 3 * j) % 16);
      scales[layout(r, j, 0)] = (r * (k / 16) + j / 16) % 127;
    }
  auto dump = [](std::vector<unsigned char> const& v) {
    std::string s;
    for (unsigned char b : v) s += hex(b);
    return s;
  };
  printf("{\"storage\":{\"rows\":%d,\"k\":%d},\"codes\":\"%s\",\"scales\":\"%s\"}\n", rows, k,
         dump(codes).c_str(), dump(scales).c_str());
}

static void nvfp4_records() {
  g_blank = 0xff;
  for (auto [m, n, k, a] : std::vector<std::tuple<int, int, int, float>>{
           {1, 39936, 6656, 1.0f}, {64, 6656, 19968, 0.37f}, {65, 256, 512, 1.0f},
           {3, 136, 256, 1.0f}, {1, 128, 320, 1.0f}, {1, 128, 72, 1.0f},
           {200, 16, 64, 1.0f}}) {
    nvfp4<EidolaNvfp4Swap64, true>("nvfp4_swap64", m, n, k, a);
    nvfp4<EidolaNvfp4Swap128, true>("nvfp4_swap128", m, n, k, a);
  }
  for (auto [m, n, k, a] : std::vector<std::tuple<int, int, int, float>>{
           {1, 39936, 6656, 1.0f}, {2048, 6656, 19968, 0.37f}, {300, 39936, 6656, 1.0f},
           {129, 264, 256, 1.0f}, {8192, 39936, 6656, 1.0f}, {4096, 256, 512, 1.0f},
           {5, 16, 64, 1.0f}}) {
    nvfp4<EidolaNvfp4Wide, false>("nvfp4_wide", m, n, k, a);
    nvfp4<EidolaNvfp4Pair, false>("nvfp4_pair", m, n, k, a);
  }
  nvfp4_storage(130, 192);
  nvfp4_storage(33, 64);
}

int main(int argc, char**) {
#if !defined(EIDOLA_ORACLE_NO_DRIVER)
  if (cuInit(0) != CUDA_SUCCESS) {
    fprintf(stderr, "cuInit failed\n");
    return 1;
  }
  // Descriptor encoding needs a current context.
  CUdevice dev;
  CUcontext ctx;
  if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS || cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS ||
      cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
    fprintf(stderr, "no device context\n");
    return 1;
  }
#endif
  if (argc > 1) {
    nvfp4_records();
    return 0;
  }
  for (auto [m, n, k] : std::vector<std::tuple<int, int, int>>{
           {1, 13824, 4096}, {37, 14848, 4096}, {300, 32768, 4096}, {5, 4096, 16384},
           {128, 128, 128}, {1000, 4096, 2048}, {4, 256, 512}, {2048, 13824, 4096}})
    fp8(m, n, k);
  for (auto [m, n, k, a] : std::vector<std::tuple<int, int, int, float>>{
           {1, 4096, 8192, 0.707f}, {37, 4096, 8192, 1.0f}, {300, 152576, 4096, 1.0f},
           {4, 4096, 8192, 0.5f}, {1, 256, 4096, 1.0f}, {2048, 4096, 8192, 0.707f},
           {64, 128, 64, 1.0f}})
    bf16(m, n, k, a);
  {
    using SC = eidola_fp8_blockwise_swap::ScaleConfig;
    for (auto [m, n, k] : std::vector<std::tuple<int, int, int>>{
             {4, 5120, 6144}, {16, 17408, 5120}, {1, 1024, 5120}, {12, 5120, 17408}, {3, 256, 512}})
      fp8_swap<EidolaFp8Swap16, SC>("fp8_swap16", m, n, k);
    for (auto [m, n, k] : std::vector<std::tuple<int, int, int>>{
             {32, 10240, 5120}, {20, 5120, 6144}, {4, 1024, 5120}})
      fp8_swap<EidolaFp8Swap32, SC>("fp8_swap32", m, n, k);
    for (auto [m, n, k] : std::vector<std::tuple<int, int, int>>{
             {64, 17408, 5120}, {36, 5120, 17408}, {64, 256, 128}, {48, 12288, 5120}})
      fp8_swap<EidolaFp8Swap64, SC>("fp8_swap64", m, n, k);
  }
  {
    using SC = eidola_fp8_blockwise_split::SwapScaleConfig;
    using WC = eidola_fp8_blockwise_split::WideScaleConfig;
    for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
             {4, 5120, 6144, 3}, {16, 5120, 17408, 2}, {1, 2048, 5120, 4}, {8, 256, 1024, 1}})
      fp8_split<EidolaFp8Split16, SC, true>("fp8_split16", m, n, k, s);
    for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
             {32, 5120, 6144, 3}, {20, 5120, 17408, 2}})
      fp8_split<EidolaFp8Split32, SC, true>("fp8_split32", m, n, k, s);
    for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
             {64, 5120, 6144, 3}, {36, 5120, 17408, 2}, {48, 2048, 5120, 4}})
      fp8_split<EidolaFp8Split64, SC, true>("fp8_split64", m, n, k, s);
    for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
             {68, 5120, 6144, 3}, {2048, 5120, 17408, 2}, {300, 2048, 5120, 4}, {3, 256, 512, 2},
             {128, 1024, 640, 5}})
      fp8_split<EidolaFp8SplitWide, WC, false>("fp8_split128", m, n, k, s);
  }
  for (auto [m, n, k, a] : std::vector<std::tuple<int, int, int, float>>{
           {1, 9856, 2048, 1.0f}, {37, 9856, 2048, 1.0f}, {300, 2048, 4096, 1.0f},
           {4, 2048, 512, 0.5f}, {2048, 1024, 2048, 1.0f}, {64, 128, 64, 1.0f},
           {3, 260, 2048, 1.0f}})
    bf16_out(m, n, k, a);
  for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
           {1, 2048, 4096, 4}, {37, 2048, 4096, 4}, {300, 260, 8192, 16}, {4, 2048, 512, 1},
           {2048, 2048, 4096, 4}})
    bf16_split(m, n, k, s);
  for (auto [m, n, k, a] : std::vector<std::tuple<int, int, int, float>>{
           {1, 12352, 2048, 1.0f}, {16, 9856, 2048, 1.0f}, {3, 1288, 2048, 0.5f},
           {1, 8192, 256, 1.0f}, {7, 2048, 512, 1.0f}, {1, 260, 2048, 1.0f}})
    bf16_swap<EidolaBf16Swap16Bf16>("bf16_swap16", m, n, k, 1, a);
  for (auto [m, n, k, s] : std::vector<std::tuple<int, int, int, int>>{
           {1, 2048, 4096, 4}, {16, 2048, 4096, 4}, {1, 260, 8192, 16}, {5, 260, 8192, 16},
           {1, 151936, 2048, 1}, {12, 256, 512, 1}})
    bf16_swap<EidolaBf16Swap16F32>("bf16_swap16_split", m, n, k, s, 1.0f);
  for (auto [g, n, k, rows, sms] : std::vector<std::tuple<int, int, int, int, int>>{
           {256, 1024, 2048, 37, 148}, {256, 2048, 512, 300, 148}, {3, 256, 128, 1, 132}})
    fp8_grouped(g, n, k, rows, sms);
  return 0;
}
