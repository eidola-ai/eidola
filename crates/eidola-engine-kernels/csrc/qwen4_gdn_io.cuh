// Packing and boundary-only publication for the Qwen4 chunked forward.
#pragma once
#include "qwen4_gdn_prefill.cuh"
#include "qwen_ops.cuh"

struct Qw4GdnIoParams {
  QwDnRecParams rec;
  Qw4GdnPrefillParams dense;
  const float *ab, *exp_a_log, *dt_bias;
  const uint32_t* runs;
  const float* carry;
  uint32_t start, reserved;
};
static_assert(sizeof(Qw4GdnIoParams) == 232);
static_assert(offsetof(Qw4GdnIoParams, dense) == 88);
static_assert(offsetof(Qw4GdnIoParams, start) == 224);

namespace q4g {
// A block per packed position, followed by a block per initial state head.
DS_FN void pack(const Qw4GdnIoParams& p, uint32_t b, uint32_t t) {
  const auto& d = p.dense;
  const auto& r = p.rec;
  const uint32_t positions = d.sequences * d.tokens;
  if (b < positions) {
    const uint32_t lane = b / d.tokens, pos = p.start + b % d.tokens;
    const auto& s = r.seqs[p.runs[lane]];
    const bool valid = pos < s.count;
    const uint64_t row = s.first + pos;
    for (uint32_t x = t; x < 4096; x += 256) {
      const uint32_t h = x / 128, j = x % 128;
      const bool active = valid && h < r.v_heads && j < r.v_dim;
      const_cast<float*>(d.v)[uint64_t(b) * 4096 + x] =
          active ? r.v[(row * r.v_heads + h) * r.v_dim + j] : 0.0f;
      if (x < 2048) {
        const bool key = valid && h < r.k_heads;
        const uint64_t at = (row * r.k_heads + h) * 128 + j;
        const_cast<float*>(d.q)[uint64_t(b) * 2048 + x] = key ? r.q[at] : 0.0f;
        const_cast<float*>(d.k)[uint64_t(b) * 2048 + x] = key ? r.k[at] : 0.0f;
      }
    }
    if (t < 32) {
      const bool active = valid && t < r.v_heads;
      const float g = active ? -p.exp_a_log[t] *
          ds::softplus32(p.ab[row * (2 * r.v_heads) + t] + p.dt_bias[t]) : 0.0f;
      const_cast<float*>(d.log_decay)[uint64_t(b) * 32 + t] = g;
      const_cast<float*>(d.beta)[uint64_t(b) * 32 + t] =
          active ? r.beta[row * r.v_heads + t] : 0.0f;
    }
    return;
  }
  const uint32_t lane = (b - positions) / 32, h = (b - positions) % 32;
  const auto& s = r.seqs[p.runs[lane]];
  const float* source = s.src == 0 ? nullptr :
      reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(s.src) + r.state_offset);
  for (uint32_t x = t; x < 128 * 128; x += 256) {
    const uint64_t at = (uint64_t(lane) * 32 + h) * 128 * 128 + x;
    const bool active = h < r.v_heads && x % 128 < r.v_dim;
    const_cast<float*>(d.initial)[at] = p.carry != nullptr ? p.carry[at] :
        (active && source != nullptr ? source[(h * 128 + x / 128) * r.v_dim + x % 128] : 0.0f);
  }
}

// Outputs only for new rows; states only for the host's named boundaries.
// The scan retains each chunk's entering state, including draft-only boundaries.
// Those temporary states are never published unless named by a host write.
DS_FN void unpack(const Qw4GdnIoParams& p, uint32_t b, uint32_t t) {
  const auto& d = p.dense;
  const auto& r = p.rec;
  const uint32_t positions = d.sequences * d.tokens;
  if (b < positions) {
    const uint32_t lane = b / d.tokens, pos = p.start + b % d.tokens;
    const auto& s = r.seqs[p.runs[lane]];
    if (pos < s.out_from || pos >= s.count) return;
    for (uint32_t x = t; x < r.v_heads * r.v_dim; x += 256)
      r.out[uint64_t(s.first + pos) * r.v_heads * r.v_dim + x] =
          d.output[uint64_t(b) * 4096 + (x / r.v_dim) * 128 + x % r.v_dim];
    return;
  }
  const uint32_t lane = (b - positions) / 32, h = (b - positions) % 32;
  if (h >= r.v_heads) return;
  const auto& s = r.seqs[p.runs[lane]];
  for (uint32_t w = 0; w < s.writes; ++w) {
    const uint32_t end = s.write_after[w];
    // A zero-length save copies the entering state. Each other boundary belongs
    // to exactly one tile, even when a long run is split into several launches.
    if (end < p.start || (p.start != 0 && end == p.start) || end > p.start + d.tokens) continue;
    const uint32_t chunk = (end - p.start) / 64;
    const float* state = chunk == 0 ? d.initial + (uint64_t(lane) * 32 + h) * 128 * 128 :
        chunk == d.tokens / 64 ? d.final_state + (uint64_t(lane) * 32 + h) * 128 * 128 :
        &static_cast<const Qw4GdnPackedChunk*>(d.scratch)[
            (uint64_t(lane) * (d.tokens / 64) + chunk) * 32 + h].state[0][0];
    float* dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s.write_dst[w]) + r.state_offset);
    for (uint32_t x = t; x < 128 * r.v_dim; x += 256)
      dst[h * 128 * r.v_dim + x] = state[(x / r.v_dim) * 128 + x % r.v_dim];
  }
}
}  // namespace q4g
