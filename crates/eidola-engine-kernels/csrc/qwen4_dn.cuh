// The Qwen4 DeltaNet's step around its recurrence: one source for the device
// (`qwen4_dn.cu`) and for the host check (`eidola-engine-cuda`'s
// `oracle/qwen4_launch_host.cc`).
//
// Before the recurrence, `dn_in` stages a pass's convolution and gate rows and
// computes each position's queries, keys, values and gates. A block an item
// copies its source row into its staged row (`dn_copy_item`, BF16 projection
// rows widened to f32), for the copies after the recurrence. A block a
// (position, key head) computes `qwk::dn_prep_block`'s values, in its
// expressions and order, from the sources of the position's taps and gates:
// a state's or the tail ring's f32 rows, or the projection's BF16 rows, whose
// f32 values are the ones the staged rows hold. No block of the launch reads a
// row any block of it writes: a source is never a staged row (one raises
// `QW_STATUS_BAD_INDEX`), so the blocks run in any order.
//
// The vector forms (`dn_in_vec_block`, `dn_out_vec_norm`, `dn_copy_item_vec`)
// compute the same values in the same expressions and order with wider blocks
// and 16-byte accesses; the executor launches them.
//
// After the recurrence, `dn_out` makes the copies the next step reads
// (`dn_copy_item`) and the gated norm (`dn_norm_item`) of each output row from
// the recurrence's row of its position. Its copies write rows that `dn_in` of
// the same step read, and its norm reads the recurrence's output, so its entry
// waits on the recurrence's grid before it reads or writes anything, as every
// Qwen4 entry does (`qwen4_dn.cu`).
#pragma once

#include "qwen4_ops.cuh"

namespace q4k {

// Words of a row a thread of a copy loads before it stores any.
constexpr uint32_t kDnCopyBatch = 8;

// Item `i` of `c`, `eidola_qwen_copy_rows`'s copy: a buffer or row out of
// range, or a source in `staged`, raises `QW_STATUS_BAD_INDEX` and copies
// nothing; a row onto itself copies nothing. A source in buffer `half` is
// BF16, its rows `stride` values apart, each value copied as its f32 bits.
template <class P>
DS_DEV void dn_copy_item(const QwCopyGroup& c, uint32_t half, uint32_t stride, uint32_t staged,
                         uint32_t i, uint32_t* status, const P& par) {
  par.run([&](uint32_t t) {
    const uint32_t sb = c.src_buf[i], db = c.dst_buf[i];
    const uint32_t sr = c.src_row[i], dr = c.dst_row[i];
    if (sb >= QW_COPY_BUFFERS || db >= QW_COPY_BUFFERS || sb == staged || sr >= c.rows[sb] ||
        dr >= c.rows[db]) {
      if (t == 0) ds::status_or(status, QW_STATUS_BAD_INDEX);
      return;
    }
    if (sb == db && sr == dr) return;
    uint32_t* dst = c.buf[db] + static_cast<uint64_t>(dr) * c.width;
    const uint32_t* src = c.buf[sb] + static_cast<uint64_t>(sr) * c.width;
    const uint16_t* src_h =
        reinterpret_cast<const uint16_t*>(c.buf[sb]) + static_cast<uint64_t>(sr) * stride;
    const uint32_t n = kBlockThreads;
    for (uint32_t w0 = t; w0 < c.width; w0 += kDnCopyBatch * n) {
      uint32_t v[kDnCopyBatch];
      QW_UNROLL
      for (uint32_t j = 0; j < kDnCopyBatch; ++j) {
        const uint32_t w = w0 + j * n;
        if (w < c.width) v[j] = sb == half ? static_cast<uint32_t>(src_h[w]) << 16 : src[w];
      }
      QW_UNROLL
      for (uint32_t j = 0; j < kDnCopyBatch; ++j) {
        const uint32_t w = w0 + j * n;
        if (w < c.width) dst[w] = v[j];
      }
    }
  });
}

// The source row of item `i` of `c`: its f32 values, or its BF16 values in
// `c.half`; neither when the item is out of range or its source is out of
// range or staged.
struct DnSource {
  const float* f;
  const uint16_t* h;
};

DS_FN bool dn_source(const Qw4DnRows& c, uint32_t i, DnSource& s) {
  s.f = nullptr;
  s.h = nullptr;
  if (i >= c.g.items) return false;
  const uint32_t b = c.g.src_buf[i], r = c.g.src_row[i];
  if (b >= QW_COPY_BUFFERS || b == c.staged || r >= c.g.rows[b]) return false;
  if (b == c.half) {
    s.h = reinterpret_cast<const uint16_t*>(c.g.buf[b]) + static_cast<uint64_t>(r) * c.stride;
  } else {
    s.f = reinterpret_cast<const float*>(c.g.buf[b]) + static_cast<uint64_t>(r) * c.g.width;
  }
  return true;
}

// Value `e` of a source row (+0 of none).
DS_FN float dn_value(const DnSource& s, uint32_t e) {
  if (s.h != nullptr) return ds::bf16_value(s.h[e]);
  return s.f != nullptr ? s.f[e] : 0.0f;
}

struct DnInShared {
  qwk::DnPrepShared prep;
  DnSource tap[4];
  DnSource ab;
};

// `qwk::dn_conv` from the taps' sources: `bf16(silu(bf16(Σ w_j · x_j)))`,
// taps oldest first, the first product starting the sum.
template <bool kFast>
DS_FN float dn_in_conv(const QwDnPrepParams& p, const DnInShared& sh, uint32_t ch) {
  const float* w = p.conv_w + static_cast<uint64_t>(ch) * 4;
  float acc = w[0] * dn_value(sh.tap[0], ch);
  for (uint32_t j = 1; j < 4; ++j) acc = acc + w[j] * dn_value(sh.tap[j], ch);
  return silu_r<kFast>(ds::bf16_round(acc));
}

// Block (position `pos`, key head `kh`): `qwk::dn_prep_block`'s values from
// the position's sources.
template <bool kFast, class P>
DS_DEV void dn_in_block(const Qw4DnInParams& in, uint32_t pos, uint32_t kh, const P& par,
                        DnInShared& sh) {
  const QwDnPrepParams& p = in.prep;
  const uint32_t kd = p.k_dim;
  const uint32_t key_dim = p.k_heads * kd;
  const uint32_t group = p.v_heads / p.k_heads;
  const uint32_t threads = kBlockThreads;
  par.run([&](uint32_t t) {
    bool ok = true;
    if (t < 4) ok = dn_source(in.conv, p.window[pos] + t, sh.tap[t]);
    if (t == 4) ok = dn_source(in.ab, pos, sh.ab);
    if (!ok) ds::status_or(in.status, QW_STATUS_BAD_INDEX);
  });
  // A thread's convolutions are computed a batch at a time before their
  // stores, so their loads overlap.
  par.run([&](uint32_t t) {
    for (uint32_t i = t; i < kd; i += threads) {
      const float q = dn_in_conv<kFast>(p, sh, kh * kd + i);
      const float k = dn_in_conv<kFast>(p, sh, key_dim + kh * kd + i);
      sh.prep.q[i] = q;
      sh.prep.k[i] = k;
    }
    const uint32_t values = group * p.v_dim;
    for (uint32_t base = 0; base < values; base += qwk::kDnPrepBatch * threads) {
      float y[qwk::kDnPrepBatch];
      QW_UNROLL
      for (uint32_t b = 0; b < qwk::kDnPrepBatch; ++b) {
        const uint32_t i = base + b * threads + t;
        y[b] = i < values ? dn_in_conv<kFast>(p, sh, 2 * key_dim + kh * values + i) : 0.0f;
      }
      QW_UNROLL
      for (uint32_t b = 0; b < qwk::kDnPrepBatch; ++b) {
        const uint32_t i = base + b * threads + t;
        if (i < values) p.v[static_cast<uint64_t>(pos) * p.v_heads * p.v_dim + kh * values + i] = y[b];
      }
    }
  });
  par.run([&](uint32_t t) {
    if (t == 0) sh.prep.rq = ds::rsqrt32(qwk::pinned_sum_sq(sh.prep.q, kd) + qwk::kL2Eps);
    if (t == 1) sh.prep.rk = ds::rsqrt32(qwk::pinned_sum_sq(sh.prep.k, kd) + qwk::kL2Eps);
  });
  par.run([&](uint32_t t) {
    const float d = static_cast<float>(sqrt(static_cast<double>(kd)));
    for (uint32_t i = t; i < kd; i += threads) {
      const uint64_t at = static_cast<uint64_t>(pos) * key_dim + kh * kd + i;
      p.q[at] = (sh.prep.q[i] * sh.prep.rq) / d;
      p.k[at] = sh.prep.k[i] * sh.prep.rk;
    }
    if (t < group) {
      const uint32_t h = kh * group + t;
      const float a = dn_value(sh.ab, h);
      const float b = dn_value(sh.ab, p.v_heads + h);
      const float g = -p.exp_a_log[h] * ds::softplus32(a + p.dt_bias[h]);
      p.beta[static_cast<uint64_t>(pos) * p.v_heads + h] = ds::bf16_round(ds::sigmoid32(b));
      p.alpha[static_cast<uint64_t>(pos) * p.v_heads + h] = ds::exp32(g);
    }
  });
}

// `dn_in`'s blocks: a (position, key head) each, position by position, then
// an item each of `conv`, then of `ab`.
DS_FN uint32_t dn_in_prep_blocks(const Qw4DnInParams& p) {
  return p.prep.positions * p.prep.k_heads;
}

// Block `b` of `dn_in`'s copies (`b` counted from the first copy block).
template <class P>
DS_DEV void dn_in_copy(const Qw4DnInParams& p, uint32_t b, const P& par) {
  const Qw4DnRows& c = b < p.conv.g.items ? p.conv : p.ab;
  const uint32_t i = b < p.conv.g.items ? b : b - p.conv.g.items;
  q4k::dn_copy_item(c.g, c.half, c.stride, c.staged, i, p.status, par);
}

// `dn_out`'s blocks: an item each of `copy`'s groups in order, then the norm's
// (`kDnNormItems` (row, head) items a block, row by row).
DS_FN uint32_t dn_out_copy_blocks(const Qw4DnOutParams& p) {
  uint32_t n = 0;
  for (uint32_t g = 0; g < p.copy.groups && g < QW_COPY_GROUPS; ++g) n += p.copy.group[g].items;
  return n;
}

// Block `b` of `dn_out`'s copies.
template <class P>
DS_DEV void dn_out_copy(const Qw4DnOutParams& p, uint32_t b, const P& par) {
  uint32_t i = b, g = 0;
  while (g < p.copy.groups && g < QW_COPY_GROUPS && i >= p.copy.group[g].items)
    i -= p.copy.group[g++].items;
  if (g >= p.copy.groups || g >= QW_COPY_GROUPS) return;
  q4k::dn_copy_item(p.copy.group[g], QW_COPY_BUFFERS, 0, QW_COPY_BUFFERS, i, p.copy.status, par);
}

// Norm item `item` of `dn_out` (output row `item / v_heads`, head
// `item % v_heads`): `dn_norm_item` over the recurrence's row of the output
// row's position.
template <bool kFast, class P>
DS_DEV void dn_out_norm(const Qw4DnOutParams& p, uint64_t item, const P& par,
                        qwk::DnNormShared& sh) {
  const QwDnNormParams& n = p.norm;
  if (item >= static_cast<uint64_t>(n.rows) * n.v_heads) return;
  const uint32_t row = static_cast<uint32_t>(item / n.v_heads);
  const uint32_t h = static_cast<uint32_t>(item % n.v_heads);
  const uint32_t from = p.o_rows[row];
  if (from >= p.o_count) {
    par.run([&](uint32_t l) {
      if (l == 0) ds::status_or(p.copy.status, QW_STATUS_BAD_INDEX);
    });
    return;
  }
  const uint64_t width = static_cast<uint64_t>(n.v_heads) * n.v_dim;
  QwDnNormParams one = n;
  one.o = n.o + from * width;
  one.z = n.z + static_cast<uint64_t>(row) * n.z_stride;
  one.out = n.out + row * width;
  one.rows = 1;
  q4k::dn_norm_item<kFast>(one, 0, h, par, sh);
}

// ---- the vector forms (`eidola_qwen4_dn_in_vec*`, `eidola_qwen4_dn_out_vec*`) ----
//
// A block of `kDnVecThreads`. dn_in's per-position work a block a (position,
// `kDnVecKeyHeads` key heads), eight consecutive channels a thread, every tap,
// weight and output moved 16 bytes at a time where the rows allow it, every load
// of a thread issued before its stores; dn_out's norm a block a (output row,
// `kDnVecNormHeads` value heads), four consecutive values a thread. The copies
// move a row with 16-byte accesses, every word a thread moves loaded before any
// is stored. Every value is the expression the forms above compute, its sums in
// their order: the bits are theirs.

constexpr uint32_t kDnVecThreads = 256;
constexpr uint32_t kDnVecKeyHeads = 4;
constexpr uint32_t kDnVecNormHeads = 8;
// 16-byte words of a row a thread of a vector copy loads before it stores any.
constexpr uint32_t kDnVecCopyBatch = 8;
// Channels a thread of dn_in's vector form convolves at once.
constexpr uint32_t kDnVecPiece = 8;

DS_FN bool dn_aligned(const void* a) { return (reinterpret_cast<uintptr_t>(a) & 15u) == 0; }

struct DnWords4 {
  uint32_t w[4];
};

DS_FN DnWords4 dn_load4(const uint32_t* p) {
#if defined(__CUDACC__)
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  return DnWords4{{u.x, u.y, u.z, u.w}};
#else
  DnWords4 v;
  std::memcpy(v.w, p, sizeof v.w);
  return v;
#endif
}
DS_FN void dn_store4(uint32_t* p, const DnWords4& v) {
#if defined(__CUDACC__)
  *reinterpret_cast<uint4*>(p) = make_uint4(v.w[0], v.w[1], v.w[2], v.w[3]);
#else
  std::memcpy(p, v.w, sizeof v.w);
#endif
}
// Four BF16 values, one 8-byte access.
DS_FN void dn_load4h(const uint16_t* p, uint16_t (&v)[4]) {
#if defined(__CUDACC__)
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  v[0] = static_cast<uint16_t>(u.x), v[1] = static_cast<uint16_t>(u.x >> 16);
  v[2] = static_cast<uint16_t>(u.y), v[3] = static_cast<uint16_t>(u.y >> 16);
#else
  std::memcpy(v, p, sizeof v);
#endif
}
DS_FN void dn_store4h(uint16_t* p, const uint16_t (&v)[4]) {
#if defined(__CUDACC__)
  *reinterpret_cast<uint2*>(p) = make_uint2(v[0] | static_cast<uint32_t>(v[1]) << 16,
                                            v[2] | static_cast<uint32_t>(v[3]) << 16);
#else
  std::memcpy(p, v, sizeof v);
#endif
}
DS_FN void dn_load4f(const float* p, float (&v)[4]) {
#if defined(__CUDACC__)
  const float4 u = *reinterpret_cast<const float4*>(p);
  v[0] = u.x, v[1] = u.y, v[2] = u.z, v[3] = u.w;
#else
  std::memcpy(v, p, sizeof v);
#endif
}
DS_FN void dn_store4f(float* p, const float (&v)[4]) {
#if defined(__CUDACC__)
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
#else
  std::memcpy(p, v, sizeof v);
#endif
}

// `dn_copy_item`'s copy with `kDnVecThreads` threads: 16-byte loads and stores
// when the rows are whole 16-byte words (eight values of a BF16 source), each
// BF16 value widened to its f32 bits in registers; else `dn_copy_item`'s word
// loop.
template <class P>
DS_DEV void dn_copy_item_vec(const QwCopyGroup& c, uint32_t half, uint32_t stride, uint32_t staged,
                             uint32_t i, uint32_t* status, const P& par) {
  par.run([&](uint32_t t) {
    const uint32_t sb = c.src_buf[i], db = c.dst_buf[i];
    const uint32_t sr = c.src_row[i], dr = c.dst_row[i];
    if (sb >= QW_COPY_BUFFERS || db >= QW_COPY_BUFFERS || sb == staged || sr >= c.rows[sb] ||
        dr >= c.rows[db]) {
      if (t == 0) ds::status_or(status, QW_STATUS_BAD_INDEX);
      return;
    }
    if (sb == db && sr == dr) return;
    uint32_t* dst = c.buf[db] + static_cast<uint64_t>(dr) * c.width;
    const uint32_t* src = c.buf[sb] + static_cast<uint64_t>(sr) * c.width;
    const uint16_t* src_h =
        reinterpret_cast<const uint16_t*>(c.buf[sb]) + static_cast<uint64_t>(sr) * stride;
    const uint32_t n = kDnVecThreads;
    const bool bf = sb == half;
    if (bf && c.width % 8 == 0 && dn_aligned(src_h) && dn_aligned(dst)) {
      const uint32_t pieces = c.width / 8;
      for (uint32_t q0 = t; q0 < pieces; q0 += kDnVecCopyBatch * n) {
        qwk::Bf16x8 v[kDnVecCopyBatch] = {};
        QW_UNROLL
        for (uint32_t j = 0; j < kDnVecCopyBatch; ++j) {
          const uint32_t q = q0 + j * n;
          if (q < pieces) v[j] = qwk::load8(src_h + 8 * q);
        }
        QW_UNROLL
        for (uint32_t j = 0; j < kDnVecCopyBatch; ++j) {
          const uint32_t q = q0 + j * n;
          if (q >= pieces) continue;
          DnWords4 lo, hi;
          QW_UNROLL
          for (uint32_t e = 0; e < 4; ++e) {
            lo.w[e] = static_cast<uint32_t>(qwk::elem8(v[j], e)) << 16;
            hi.w[e] = static_cast<uint32_t>(qwk::elem8(v[j], 4 + e)) << 16;
          }
          dn_store4(dst + 8 * q, lo);
          dn_store4(dst + 8 * q + 4, hi);
        }
      }
      return;
    }
    if (!bf && c.width % 4 == 0 && dn_aligned(src) && dn_aligned(dst)) {
      const uint32_t words = c.width / 4;
      for (uint32_t q0 = t; q0 < words; q0 += kDnVecCopyBatch * n) {
        DnWords4 v[kDnVecCopyBatch] = {};
        QW_UNROLL
        for (uint32_t j = 0; j < kDnVecCopyBatch; ++j) {
          const uint32_t q = q0 + j * n;
          if (q < words) v[j] = dn_load4(src + 4 * q);
        }
        QW_UNROLL
        for (uint32_t j = 0; j < kDnVecCopyBatch; ++j) {
          const uint32_t q = q0 + j * n;
          if (q < words) dn_store4(dst + 4 * q, v[j]);
        }
      }
      return;
    }
    for (uint32_t w0 = t; w0 < c.width; w0 += kDnCopyBatch * n) {
      uint32_t v[kDnCopyBatch] = {};
      QW_UNROLL
      for (uint32_t j = 0; j < kDnCopyBatch; ++j) {
        const uint32_t w = w0 + j * n;
        if (w < c.width) v[j] = bf ? static_cast<uint32_t>(src_h[w]) << 16 : src[w];
      }
      QW_UNROLL
      for (uint32_t j = 0; j < kDnCopyBatch; ++j) {
        const uint32_t w = w0 + j * n;
        if (w < c.width) dst[w] = v[j];
      }
    }
  });
}

// `dn_in_conv` of channel `ch` from the taps `tap`.
template <bool kFast>
DS_FN float dn_vec_conv(const QwDnPrepParams& p, const DnSource* tap, uint32_t ch) {
  const float* w = p.conv_w + static_cast<uint64_t>(ch) * 4;
  float acc = w[0] * dn_value(tap[0], ch);
  for (uint32_t j = 1; j < 4; ++j) acc = acc + w[j] * dn_value(tap[j], ch);
  return silu_r<kFast>(ds::bf16_round(acc));
}

// Values `ch .. ch + 7` of a source row (+0 of none), with 16-byte loads.
DS_FN void dn_value8(const DnSource& s, uint32_t ch, float (&x)[kDnVecPiece]) {
  if (s.h != nullptr) {
    const qwk::Bf16x8 v = qwk::load8(s.h + ch);
    QW_UNROLL
    for (uint32_t e = 0; e < kDnVecPiece; ++e) x[e] = ds::bf16_value(qwk::elem8(v, e));
  } else if (s.f != nullptr) {
    const qwk::F32x8 v = qwk::load8f(s.f + ch);
    QW_UNROLL
    for (uint32_t e = 0; e < kDnVecPiece; ++e) x[e] = v.f[e];
  } else {
    QW_UNROLL
    for (uint32_t e = 0; e < kDnVecPiece; ++e) x[e] = 0.0f;
  }
}

DS_FN bool dn_source_aligned(const DnSource& s) {
  return s.h != nullptr ? dn_aligned(s.h) : (s.f == nullptr || dn_aligned(s.f));
}

template <uint32_t kHeads = kDnVecKeyHeads, uint32_t kHeadStride = qwk::kKeyDim,
          uint32_t kLaneStride = 16>
struct DnInVecSharedShape {
  DnSource tap[4];
  DnSource ab;
  alignas(16) float q[kHeads * kHeadStride];
  alignas(16) float k[kHeads * kHeadStride];
  float lanes[2 * kHeads][kLaneStride];
  float tail[2 * kHeads];
  float r[2 * kHeads];
};

using DnInVecShared = DnInVecSharedShape<>;

// dn_in's vector form's prep blocks: `ceil(k_heads / kDnVecKeyHeads)` a
// position, position by position.
DS_FN uint32_t dn_in_vec_heads(const Qw4DnInParams& p) {
  return (p.prep.k_heads + kDnVecKeyHeads - 1) / kDnVecKeyHeads;
}
DS_FN uint32_t dn_in_vec_prep_blocks(const Qw4DnInParams& p) {
  return p.prep.positions * dn_in_vec_heads(p);
}

// Block `b` of dn_in's vector form's prep: `dn_in_block`'s values for key heads
// `kh0 .. kh0 + nh` of its position. The channels the block convolves are its
// heads' queries, then their keys, then their values, eight a piece; piece `c`
// of the three is thread `c`'s (and `c + kDnVecThreads`'s, ...).
template <bool kFast, class P>
DS_DEV void dn_in_vec_block(const Qw4DnInParams& in, uint32_t b, const P& par,
                            DnInVecShared& sh) {
  const QwDnPrepParams& p = in.prep;
  const uint32_t per = dn_in_vec_heads(in);
  const uint32_t pos = b / per;
  const uint32_t kh0 = (b % per) * kDnVecKeyHeads;
  const uint32_t nh = p.k_heads - kh0 < kDnVecKeyHeads ? p.k_heads - kh0 : kDnVecKeyHeads;
  const uint32_t kd = p.k_dim;
  const uint32_t key_dim = p.k_heads * kd;
  const uint32_t group = p.v_heads / p.k_heads;
  const uint32_t values = group * p.v_dim;
  const uint32_t lq = nh * kd, lv = nh * values;
  float* v_row = p.v + static_cast<uint64_t>(pos) * p.v_heads * p.v_dim + kh0 * values;
  // Whole pieces everywhere: the segments, the weights and every output row.
  const bool wide_rows = kd % kDnVecPiece == 0 && values % kDnVecPiece == 0 &&
                         dn_aligned(p.conv_w) && dn_aligned(v_row) && dn_aligned(p.q) &&
                         dn_aligned(p.k) && key_dim % 4 == 0;
  par.run([&](uint32_t t) {
    bool ok = true;
    if (t < 4) ok = dn_source(in.conv, p.window[pos] + t, sh.tap[t]);
    if (t == 4) ok = dn_source(in.ab, pos, sh.ab);
    if (!ok) ds::status_or(in.status, QW_STATUS_BAD_INDEX);
  });
  par.run([&](uint32_t t) {
    const bool wide = wide_rows && dn_source_aligned(sh.tap[0]) && dn_source_aligned(sh.tap[1]) &&
                      dn_source_aligned(sh.tap[2]) && dn_source_aligned(sh.tap[3]);
    const uint32_t pq = (lq + kDnVecPiece - 1) / kDnVecPiece;
    const uint32_t pv = (lv + kDnVecPiece - 1) / kDnVecPiece;
    for (uint32_t c = t; c < 2 * pq + pv; c += kDnVecThreads) {
      // The piece's segment: 0 queries, 1 keys, 2 values; its first channel and
      // its offset in the segment.
      const uint32_t seg = c < pq ? 0u : (c < 2 * pq ? 1u : 2u);
      const uint32_t off = (c - (seg == 0 ? 0u : (seg == 1 ? pq : 2 * pq))) * kDnVecPiece;
      const uint32_t len = seg == 2 ? lv : lq;
      const uint32_t ch = seg == 0   ? kh0 * kd + off
                          : seg == 1 ? key_dim + kh0 * kd + off
                                     : 2 * key_dim + kh0 * values + off;
      const uint32_t valid = len - off < kDnVecPiece ? len - off : kDnVecPiece;
      float y[kDnVecPiece];
      if (wide) {
        float x[4][kDnVecPiece];
        float w[4 * kDnVecPiece];
        QW_UNROLL
        for (uint32_t j = 0; j < 4; ++j) dn_value8(sh.tap[j], ch, x[j]);
        QW_UNROLL
        for (uint32_t q = 0; q < 4; ++q) {
          const qwk::F32x8 f = qwk::load8f(p.conv_w + static_cast<uint64_t>(ch) * 4 + 8 * q);
          QW_UNROLL
          for (uint32_t e = 0; e < 8; ++e) w[8 * q + e] = f.f[e];
        }
        QW_UNROLL
        for (uint32_t e = 0; e < kDnVecPiece; ++e) {
          float acc = w[4 * e] * x[0][e];
          QW_UNROLL
          for (uint32_t j = 1; j < 4; ++j) acc = acc + w[4 * e + j] * x[j][e];
          y[e] = silu_r<kFast>(ds::bf16_round(acc));
        }
      } else {
        for (uint32_t e = 0; e < kDnVecPiece; ++e) {
          y[e] = e < valid ? dn_vec_conv<kFast>(p, sh.tap, ch + e) : 0.0f;
        }
      }
      if (seg < 2) {
        float* dst = (seg == 0 ? sh.q : sh.k) + off;
        for (uint32_t e = 0; e < valid; ++e) dst[e] = y[e];
      } else if (wide) {
        qwk::F32x8 f;
        QW_UNROLL
        for (uint32_t e = 0; e < kDnVecPiece; ++e) f.f[e] = y[e];
        qwk::store8f(v_row + off, f);
      } else {
        for (uint32_t e = 0; e < valid; ++e) v_row[off + e] = y[e];
      }
    }
  });
  // `pinned_sum_sq` of each head's queries (unit `u < nh`) and keys (`nh + u`):
  // lane `l` of unit `u` is thread `16 u + l`, the unit's tail thread
  // `16 · 2 kDnVecKeyHeads + u`.
  const uint32_t units = 2 * nh;
  const uint32_t full = kd & ~15u;
  par.run([&](uint32_t t) {
    if (t < 16 * units) {
      const uint32_t u = t / 16, l = t % 16;
      const float* x = u < nh ? sh.q + u * kd : sh.k + (u - nh) * kd;
      float acc = 0.0f;
      for (uint32_t i = l; i < full; i += 16) acc = acc + x[i] * x[i];
      sh.lanes[u][l] = acc;
    } else if (t >= 32 * kDnVecKeyHeads && t < 32 * kDnVecKeyHeads + units) {
      const uint32_t u = t - 32 * kDnVecKeyHeads;
      const float* x = u < nh ? sh.q + u * kd : sh.k + (u - nh) * kd;
      float tail = 0.0f;
      for (uint32_t i = full; i < kd; ++i) tail = tail + x[i] * x[i];
      sh.tail[u] = tail;
    }
  });
  par.run([&](uint32_t t) {
    if (t < units) sh.r[t] = ds::rsqrt32(unit_reduce(sh.lanes[t], sh.tail[t]) + qwk::kL2Eps);
  });
  par.run([&](uint32_t t) {
    const float d = static_cast<float>(sqrt(static_cast<double>(kd)));
    const uint64_t at0 = static_cast<uint64_t>(pos) * key_dim + kh0 * kd;
    if (wide_rows) {
      for (uint32_t c = t; c < 2 * lq / 4; c += kDnVecThreads) {
        const bool keys = c >= lq / 4;
        const uint32_t i = 4 * c - (keys ? lq : 0);
        const float r = sh.r[(keys ? nh : 0) + i / kd];
        float o[4];
        QW_UNROLL
        for (uint32_t e = 0; e < 4; ++e) {
          o[e] = keys ? sh.k[i + e] * r : (sh.q[i + e] * r) / d;
        }
        dn_store4f((keys ? p.k : p.q) + at0 + i, o);
      }
    } else {
      for (uint32_t i = t; i < lq; i += kDnVecThreads) {
        p.q[at0 + i] = (sh.q[i] * sh.r[i / kd]) / d;
        p.k[at0 + i] = sh.k[i] * sh.r[nh + i / kd];
      }
    }
    if (t < nh * group) {
      const uint32_t h = kh0 * group + t;
      const float a = dn_value(sh.ab, h);
      const float bb = dn_value(sh.ab, p.v_heads + h);
      const float g = -p.exp_a_log[h] * ds::softplus32(a + p.dt_bias[h]);
      p.beta[static_cast<uint64_t>(pos) * p.v_heads + h] = ds::bf16_round(ds::sigmoid32(bb));
      p.alpha[static_cast<uint64_t>(pos) * p.v_heads + h] = ds::exp32(g);
    }
  });
}

// The released head geometry with adjacent channel pieces across a warp. Each
// channel's four weights are loaded together and its taps are prefetched before
// the multiply/add chain. Shared queries, keys and the pinned reduction retain
// the vector form's values and arithmetic; ownership and storage strides change.
template <bool kFast, uint32_t kHeads, uint32_t kPiece = 1, class P, class Sh>
DS_DEV void dn_in_coalesced_block(const Qw4DnInParams& in, uint32_t b, const P& par,
                                  Sh& sh) {
  const QwDnPrepParams& p = in.prep;
  constexpr uint32_t kd = 128, nh = kHeads, group = 2;
  // Adjacent half-warps read different banks; factor threads also read
  // distinct banks from the separately padded lane rows.
  constexpr uint32_t stride = 144;
  constexpr uint32_t lq = nh * kd, lv = nh * group * kd;
  constexpr uint32_t per = 16 / nh;
  const uint32_t pos = b / per, kh0 = (b % per) * nh;
  constexpr uint32_t key_dim = 16 * kd;
  par.run([&](uint32_t t) {
    bool ok = true;
    if (t < 4) ok = dn_source(in.conv, p.window[pos] + t, sh.tap[t]);
    if (!ok) ds::status_or(in.status, QW_STATUS_BAD_INDEX);
  });
  par.run([&](uint32_t t) {
    QW_UNROLL
    for (uint32_t c = t * kPiece; c < 2 * lq + lv; c += kDnVecThreads * kPiece) {
      const uint32_t seg = c < lq ? 0u : (c < 2 * lq ? 1u : 2u);
      const uint32_t off = c - (seg == 0 ? 0u : (seg == 1 ? lq : 2 * lq));
      const uint32_t ch = seg == 0 ? kh0 * kd + off
                          : seg == 1 ? key_dim + kh0 * kd + off
                                     : 2 * key_dim + kh0 * group * kd + off;
      const uint32_t shared_at = (off / kd) * stride + off % kd;
      if constexpr (kPiece == 1) {
        float w[4];
        dn_load4f(p.conv_w + static_cast<uint64_t>(ch) * 4, w);
        float acc = w[0] * dn_value(sh.tap[0], ch);
        QW_UNROLL
        for (uint32_t j = 1; j < 4; ++j) acc = acc + w[j] * dn_value(sh.tap[j], ch);
        const float y = silu_r<kFast>(ds::bf16_round(acc));
        if (seg == 0) sh.q[shared_at] = y;
        else if (seg == 1) sh.k[shared_at] = y;
        else p.v[static_cast<uint64_t>(pos) * p.v_heads * kd + kh0 * group * kd + off] = y;
      } else {
        float w[kPiece][4], x[4][kPiece];
        QW_UNROLL
        for (uint32_t e = 0; e < kPiece; ++e)
          dn_load4f(p.conv_w + static_cast<uint64_t>(ch + e) * 4, w[e]);
        QW_UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
          QW_UNROLL
          for (uint32_t e = 0; e < kPiece; ++e) x[j][e] = dn_value(sh.tap[j], ch + e);
        }
        float y[kPiece];
        QW_UNROLL
        for (uint32_t e = 0; e < kPiece; ++e) {
          float acc = w[e][0] * x[0][e];
          QW_UNROLL
          for (uint32_t j = 1; j < 4; ++j) acc = acc + w[e][j] * x[j][e];
          y[e] = silu_r<kFast>(ds::bf16_round(acc));
        }
        if constexpr (kPiece == 4) {
          if (seg == 0) dn_store4f(sh.q + shared_at, y);
          else if (seg == 1) dn_store4f(sh.k + shared_at, y);
          else {
            float* dst = p.v + static_cast<uint64_t>(pos) * p.v_heads * kd + kh0 * group * kd + off;
            if (dn_aligned(dst)) dn_store4f(dst, y);
            else {
              QW_UNROLL
              for (uint32_t e = 0; e < kPiece; ++e) dst[e] = y[e];
            }
          }
        } else {
          QW_UNROLL
          for (uint32_t e = 0; e < kPiece; ++e) {
            if (seg == 0) sh.q[shared_at + e] = y[e];
            else if (seg == 1) sh.k[shared_at + e] = y[e];
            else p.v[static_cast<uint64_t>(pos) * p.v_heads * kd + kh0 * group * kd + off + e] = y[e];
          }
        }
      }
    }
  });
  par.run([&](uint32_t t) {
    if (t < 16 * 2 * nh) {
      const uint32_t u = t / 16, l = t % 16;
      const float* x = u < nh ? sh.q + u * stride : sh.k + (u - nh) * stride;
      float acc = 0.0f;
      QW_UNROLL
      for (uint32_t i = l; i < kd; i += 16) acc = acc + x[i] * x[i];
      sh.lanes[u][l] = acc;
    }
  });
  par.run([&](uint32_t t) {
    if (t < 2 * nh) sh.r[t] = ds::rsqrt32(unit_reduce(sh.lanes[t], 0.0f) + qwk::kL2Eps);
  });
  par.run([&](uint32_t t) {
    const float d = static_cast<float>(sqrt(static_cast<double>(kd)));
    const uint64_t at0 = static_cast<uint64_t>(pos) * key_dim + kh0 * kd;
    for (uint32_t i = t; i < lq; i += kDnVecThreads) {
      const uint32_t si = (i / kd) * stride + i % kd;
      p.q[at0 + i] = (sh.q[si] * sh.r[i / kd]) / d;
      p.k[at0 + i] = sh.k[si] * sh.r[nh + i / kd];
    }
  });
}

// Gate rows use full warps and share their source loads with the staging copy.
// The source is never a staged row, so these blocks are independent of prep.
template <class P>
DS_DEV void dn_in_gate_copy(const Qw4DnInParams& in, uint32_t b, const P& par) {
  const QwDnPrepParams& p = in.prep;
  const Qw4DnRows& rows = in.ab;
  const QwCopyGroup& c = rows.g;
  par.run([&](uint32_t t) {
    const uint64_t item = static_cast<uint64_t>(b) * kDnVecThreads + t;
    const uint32_t pos = static_cast<uint32_t>(item / 32), h = item % 32;
    if (pos >= p.positions && pos >= c.items) return;
    DnSource source;
    const bool ok = dn_source(rows, pos, source);
    if (!ok) ds::status_or(in.status, QW_STATUS_BAD_INDEX);
    uint32_t a_bits = 0, b_bits = 0;
    if (source.h != nullptr) {
      a_bits = static_cast<uint32_t>(source.h[h]) << 16;
      b_bits = static_cast<uint32_t>(source.h[32 + h]) << 16;
    } else if (source.f != nullptr) {
      a_bits = reinterpret_cast<const uint32_t*>(source.f)[h];
      b_bits = reinterpret_cast<const uint32_t*>(source.f)[32 + h];
    }
    if (pos < c.items) {
      const uint32_t db = c.dst_buf[pos], dr = c.dst_row[pos];
      if (!ok || db >= QW_COPY_BUFFERS || dr >= c.rows[db]) {
        ds::status_or(in.status, QW_STATUS_BAD_INDEX);
      } else if (c.src_buf[pos] != db || c.src_row[pos] != dr) {
        uint32_t* dst = c.buf[db] + static_cast<uint64_t>(dr) * 64;
        dst[h] = a_bits;
        dst[32 + h] = b_bits;
      }
    }
    if (pos < p.positions) {
      const float a = ds::f32_from_bits(a_bits), bb = ds::f32_from_bits(b_bits);
      const float g = -p.exp_a_log[h] * ds::softplus32(a + p.dt_bias[h]);
      p.beta[static_cast<uint64_t>(pos) * 32 + h] = ds::bf16_round(ds::sigmoid32(bb));
      p.alpha[static_cast<uint64_t>(pos) * 32 + h] = ds::exp32(g);
    }
  });
}

// Block `b` of dn_in's vector form's copies (`b` counted from the first copy
// block): an item each of `conv`, then of `ab`.
template <class P>
DS_DEV void dn_in_vec_copy(const Qw4DnInParams& p, uint32_t b, const P& par) {
  const Qw4DnRows& c = b < p.conv.g.items ? p.conv : p.ab;
  const uint32_t i = b < p.conv.g.items ? b : b - p.conv.g.items;
  dn_copy_item_vec(c.g, c.half, c.stride, c.staged, i, p.status, par);
}

// Block `b` of dn_out's vector form's copies.
template <class P>
DS_DEV void dn_out_vec_copy(const Qw4DnOutParams& p, uint32_t b, const P& par) {
  uint32_t i = b, g = 0;
  while (g < p.copy.groups && g < QW_COPY_GROUPS && i >= p.copy.group[g].items)
    i -= p.copy.group[g++].items;
  if (g >= p.copy.groups || g >= QW_COPY_GROUPS) return;
  dn_copy_item_vec(p.copy.group[g], QW_COPY_BUFFERS, 0, QW_COPY_BUFFERS, i, p.copy.status, par);
}

struct QW_ALIGN16 DnOutVecShared {
  float o[kDnVecNormHeads * qwk::kDnNormMax];
  float lanes[kDnVecNormHeads][16];
  float tail[kDnVecNormHeads];
  float r[kDnVecNormHeads];
};

// dn_out's vector form's norm blocks: `ceil(v_heads / kDnVecNormHeads)` an
// output row, row by row.
DS_FN uint32_t dn_out_vec_heads(const Qw4DnOutParams& p) {
  return (p.norm.v_heads + kDnVecNormHeads - 1) / kDnVecNormHeads;
}

// Norm block `b` of dn_out's vector form: `dn_out_norm` of value heads
// `h0 .. h0 + nh` of its output row, the heads' outputs staged in shared
// memory, lane `l` of head `u` thread `16 u + l`, the head's tail thread
// `16 kDnVecNormHeads + u`, its factor thread `u`.
template <bool kFast, class P>
DS_DEV void dn_out_vec_norm(const Qw4DnOutParams& p, uint32_t b, const P& par,
                            DnOutVecShared& sh) {
  const QwDnNormParams& n = p.norm;
  const uint32_t per = dn_out_vec_heads(p);
  const uint32_t row = b / per;
  if (row >= n.rows) return;
  const uint32_t h0 = (b % per) * kDnVecNormHeads;
  const uint32_t nh = n.v_heads - h0 < kDnVecNormHeads ? n.v_heads - h0 : kDnVecNormHeads;
  const uint32_t from = p.o_rows[row];
  if (from >= p.o_count) {
    par.run([&](uint32_t t) {
      if (t == 0) ds::status_or(p.copy.status, QW_STATUS_BAD_INDEX);
    });
    return;
  }
  const uint32_t vd = n.v_dim;
  const uint32_t span = nh * vd;
  const uint64_t width = static_cast<uint64_t>(n.v_heads) * vd;
  const float* o = n.o + from * width + h0 * vd;
  const uint16_t* z = n.z + static_cast<uint64_t>(row) * n.z_stride + h0 * vd;
  uint16_t* out = n.out + row * width + h0 * vd;
  const bool wide = qwk::dn_norm_vectors(n);
  par.run([&](uint32_t t) {
    for (uint32_t v0 = 4 * t; v0 < span; v0 += 4 * kDnVecThreads) {
      if (wide) {
        float v[4];
        dn_load4f(o + v0, v);
        dn_store4f(sh.o + v0, v);
      } else {
        for (uint32_t e = 0; e < 4 && v0 + e < span; ++e) sh.o[v0 + e] = o[v0 + e];
      }
    }
  });
  const uint32_t full = vd & ~15u;
  par.run([&](uint32_t t) {
    if (t < 16 * nh) {
      const uint32_t u = t / 16, l = t % 16;
      const float* x = sh.o + u * vd;
      float acc = 0.0f;
      for (uint32_t i = l; i < full; i += 16) acc = acc + x[i] * x[i];
      sh.lanes[u][l] = acc;
    } else if (t >= 16 * kDnVecNormHeads && t < 16 * kDnVecNormHeads + nh) {
      const uint32_t u = t - 16 * kDnVecNormHeads;
      const float* x = sh.o + u * vd;
      float tail = 0.0f;
      for (uint32_t i = full; i < vd; ++i) tail = tail + x[i] * x[i];
      sh.tail[u] = tail;
    }
  });
  par.run([&](uint32_t t) {
    if (t < nh) sh.r[t] = ds::rms_factor(unit_reduce(sh.lanes[t], sh.tail[t]), vd, n.eps);
  });
  par.run([&](uint32_t t) {
    for (uint32_t v0 = 4 * t; v0 < span; v0 += 4 * kDnVecThreads) {
      if (wide) {
        // A whole four lies in one head (`v_dim` a multiple of four).
        const uint32_t u = v0 / vd, i = v0 % vd;
        float w[4];
        uint16_t zb[4], y[4];
        dn_load4f(n.weight + i, w);
        dn_load4h(z + v0, zb);
        QW_UNROLL
        for (uint32_t e = 0; e < 4; ++e) y[e] = dn_norm_value<kFast>(sh.o[v0 + e], sh.r[u], w[e], zb[e]);
        dn_store4h(out + v0, y);
      } else {
        for (uint32_t e = 0; e < 4 && v0 + e < span; ++e) {
          const uint32_t v = v0 + e;
          out[v] = dn_norm_value<kFast>(sh.o[v], sh.r[v / vd], n.weight[v % vd], z[v]);
        }
      }
    }
  });
}

template <uint32_t kHeads>
struct QW_ALIGN16 DnOutModelShared {
  float o[kHeads * 144];
  float lanes[kHeads][17];
  float r[kHeads];
};

// The released 128-wide gated norm. Padding separates both the half-warps'
// input rows and the factor threads' lane rows across shared-memory banks.
// Each lane's squares and the final tree keep the general vector form's order.
template <bool kFast, uint32_t kHeads, class P>
DS_DEV void dn_out_model_norm(const Qw4DnOutParams& p, uint32_t b, const P& par,
                              DnOutModelShared<kHeads>& sh) {
  const QwDnNormParams& n = p.norm;
  constexpr uint32_t vd = 128, stride = 144, width = 32 * vd;
  constexpr uint32_t per = 32 / kHeads, span = kHeads * vd;
  const uint32_t row = b / per, h0 = (b % per) * kHeads;
  if (row >= n.rows) return;
  const uint32_t from = p.o_rows[row];
  if (from >= p.o_count) {
    par.run([&](uint32_t t) {
      if (t == 0) ds::status_or(p.copy.status, QW_STATUS_BAD_INDEX);
    });
    return;
  }
  const float* o = n.o + static_cast<uint64_t>(from) * width + h0 * vd;
  const uint16_t* z = n.z + static_cast<uint64_t>(row) * n.z_stride + h0 * vd;
  uint16_t* out = n.out + static_cast<uint64_t>(row) * width + h0 * vd;
  const bool wide = qwk::dn_norm_vectors(n);
  par.run([&](uint32_t t) {
    for (uint32_t v0 = 4 * t; v0 < span; v0 += 4 * kDnVecThreads) {
      const uint32_t at = (v0 / vd) * stride + v0 % vd;
      if (wide) {
        float v[4];
        dn_load4f(o + v0, v);
        dn_store4f(sh.o + at, v);
      } else {
        for (uint32_t e = 0; e < 4; ++e) sh.o[at + e] = o[v0 + e];
      }
    }
  });
  par.run([&](uint32_t t) {
    if (t < 16 * kHeads) {
      const uint32_t u = t / 16, l = t % 16;
      const float* x = sh.o + u * stride;
      float acc = 0.0f;
      QW_UNROLL
      for (uint32_t i = l; i < vd; i += 16) acc = acc + x[i] * x[i];
      sh.lanes[u][l] = acc;
    }
  });
  par.run([&](uint32_t t) {
    if (t < kHeads) sh.r[t] = ds::rms_factor(unit_reduce(sh.lanes[t], 0.0f), vd, n.eps);
  });
  par.run([&](uint32_t t) {
    for (uint32_t v0 = 4 * t; v0 < span; v0 += 4 * kDnVecThreads) {
      const uint32_t u = v0 / vd, i = v0 % vd, at = u * stride + i;
      if (wide) {
        float w[4];
        uint16_t zb[4], y[4];
        dn_load4f(n.weight + i, w);
        dn_load4h(z + v0, zb);
        QW_UNROLL
        for (uint32_t e = 0; e < 4; ++e)
          y[e] = dn_norm_value<kFast>(sh.o[at + e], sh.r[u], w[e], zb[e]);
        dn_store4h(out + v0, y);
      } else {
        for (uint32_t e = 0; e < 4; ++e)
          out[v0 + e] = dn_norm_value<kFast>(sh.o[at + e], sh.r[u], n.weight[i + e], z[v0 + e]);
      }
    }
  });
}

}  // namespace q4k
