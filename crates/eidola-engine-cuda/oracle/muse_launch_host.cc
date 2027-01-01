// The Muse Glimmer 1.5 kernels' bodies (`eidola-engine-kernels`'
// `csrc/muse_ops.cuh`, the C++ a GPU compiles) as a host library: one function
// a launch, repeating its kernel's entry over the grid the Rust wrapper
// computed. Blocks and threads run in descending order and shared memory starts
// as garbage, so a body that reads what another thread writes inside a phase,
// or shared memory it never wrote, shows up. Dev-only: built by the crate's
// tests with the system C++ compiler at `-ffp-contract=off`.

#include <cstdint>
#include <cstring>

#include "muse_ops.cuh"

namespace {

template <class F>
void blocks(uint32_t gx, uint32_t gy, F f) {
  for (uint32_t y = gy; y-- > 0;)
    for (uint32_t x = gx; x-- > 0;) f(x, y);
}
template <class F>
void threads(uint32_t gx, uint32_t gy, F f) {
  blocks(gx, gy, [&](uint32_t x, uint32_t y) {
    for (uint32_t t = muk::kThreads; t-- > 0;) f(x, y, t);
  });
}

}  // namespace

extern "C" {

void muse_host_quant(const MuQuantParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t, uint32_t t) {
    muk::quant_thread(*p, x * muk::kThreads + t);
  });
}

void muse_host_gate(const MuGateParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t y, uint32_t t) { muk::gate_thread(*p, x, y, t); });
}

void muse_host_norms(const MuNormsParams* p, uint32_t gx, uint32_t gy) {
  blocks(gx, gy, [&](uint32_t x, uint32_t) {
    static thread_local muk::NormsShared sh;
    std::memset(static_cast<void*>(&sh), 0xa5, sizeof sh);
    muk::norms_block(*p, x, ds::Par{muk::kThreads, true}, sh);
  });
}

void muse_host_heads(const MuHeadsParams* p, uint32_t gx, uint32_t gy) {
  blocks(gx, gy, [&](uint32_t x, uint32_t) {
    for (uint32_t w = muk::kHeadWarps; w-- > 0;) {
      muk::HeadShared sh;
      std::memset(static_cast<void*>(&sh), 0xa5, sizeof sh);
      const uint64_t item = static_cast<uint64_t>(x) * muk::kHeadWarps + w;
      if (item >= static_cast<uint64_t>(p->rows) * p->heads) continue;
      muk::head_item(*p, static_cast<uint32_t>(item / p->heads),
                     static_cast<uint32_t>(item % p->heads), qwk::WarpPar{}, sh);
    }
  });
}

void muse_host_attn(const MuAttnParams* p, uint32_t gx, uint32_t gy) {
  blocks(gx, gy, [&](uint32_t x, uint32_t y) {
    qwk::AttnShared sh;
    std::memset(static_cast<void*>(&sh), 0xa5, sizeof sh);
    muk::attn_block(*p, y, x, ds::Par{qwk::kElementThreads, true}, sh);
  });
}

void muse_host_cap(const MuCapParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t y, uint32_t t) { muk::cap_thread(*p, x, y, t); });
}

void muse_host_conv(const MuConvParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t y, uint32_t t) { muk::conv_thread(*p, x, y, t); });
}

void muse_host_top(const MuTopParams* p, uint32_t gx, uint32_t gy) {
  blocks(gx, gy, [&](uint32_t x, uint32_t) {
    static thread_local muk::TopShared sh;
    std::memset(static_cast<void*>(&sh), 0xa5, sizeof sh);
    muk::top_block(*p, x, ds::Par{muk::kThreads, true}, sh);
  });
}

void muse_host_scores(const MuScoresParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t, uint32_t t) { muk::scores_thread(*p, x, t); });
}

void muse_host_path(const MuPathParams* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t, uint32_t t) {
    muk::path_thread(*p, x * muk::kThreads + t);
  });
}

void muse_host_lin4(const MuLin4Params* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t y, uint32_t t) { muk::lin4_thread(*p, x, y, t); });
}

void muse_host_lin16(const MuLin16Params* p, uint32_t gx, uint32_t gy) {
  threads(gx, gy, [&](uint32_t x, uint32_t y, uint32_t t) { muk::lin16_thread(*p, x, y, t); });
}

// The scalar functions, of a value's bits: `silu`, `sigmoid` and `tanh` rounded to BF16;
// then the codes, with an E4M3 code's value.
uint32_t muse_host_silu(uint32_t x) { return muk::bf16x2(muk::silu(ds::f32_from_bits(x)), 0.0f); }
uint32_t muse_host_sigmoid(uint32_t x) {
  return muk::bf16x2(muk::sigmoid(ds::f32_from_bits(x)), 0.0f);
}
uint32_t muse_host_tanh(uint32_t x) { return muk::bf16x2(muk::tanh(ds::f32_from_bits(x)), 0.0f); }
uint32_t muse_host_e2m1(uint32_t x) { return muk::e2m1_code(ds::f32_from_bits(x)); }
uint32_t muse_host_e4m3(uint32_t x) { return muk::e4m3_scale(ds::f32_from_bits(x)).code; }
uint32_t muse_host_e4m3_value(uint32_t x) {
  return ds::f32_bits(muk::e4m3_scale(ds::f32_from_bits(x)).value);
}

}  // extern "C"
