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
// the position's sources, and with `in.g` each value head's log decay `g`.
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
      const uint64_t at = static_cast<uint64_t>(pos) * p.v_heads + h;
      p.beta[at] = ds::bf16_round(ds::sigmoid32(b));
      p.alpha[at] = ds::exp32(g);
      if (in.g != nullptr) in.g[at] = g;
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

}  // namespace q4k
