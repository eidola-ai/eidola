// Parameter structs of the Qwen4 kernels: the by-value argument of each kernel
// family, mirrored field for field by `eidola-engine-cuda`'s `src/qwen4/abi.rs`.
// Sizes, alignments and offsets are asserted here and there. A kernel's
// launch-contract record carries `sizeof` its struct.
//
// The conventions are `qwen_abi.cuh`'s: device addresses, dense row-major
// arrays with a row's stride in elements, BF16 arrays holding the stored bits
// (`ds::bf16_store`), f32 arrays holding what the reference keeps in f32, and a
// row computed from that row's inputs alone on a grid that is a function of the
// row count and the widths only. Norm weights are `1 + w` in f32.
//
// The residual streams of a row are `streams` consecutive runs of `hidden`
// values (stream `s` at `s · hidden`).
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen_abi.cuh"

// A table row an n-gram head names at or past the table's rows (the row reads
// as zeros).
constexpr uint32_t QW4_STATUS_BAD_ROW = 0x800u;

// Most tokens an n-gram hashes together, streams a mixer weighs, convolution
// taps of the n-gram injection.
constexpr uint32_t QW4_NGRAM_MAX = 4;
constexpr uint32_t QW4_STREAMS_MAX = 8;
constexpr uint32_t QW4_TAPS_MAX = 8;
// Widest stream the per-stream kernels stage.
constexpr uint32_t QW4_HIDDEN_MAX = 4096;

// ---- the hashed n-gram embedding (`ngram::row_ids`, `NgramTable::row_into`) ----

// Row `r`'s concatenated head rows `E` (heads · head_dim, head-major). Its
// context is `tokens[r]` and the `ngram_size − 1` raw ids before it,
// `context[r]` oldest first; walking back from the newest, every id older than
// the first `reset_token` met becomes `reset_token`. For each order
// `n = 2 … ngram_size` the mixed id is `c_0·M_0 ⊕ … ⊕ c_{n−1}·M_{n−1}` (u64),
// and order `n`'s `heads_per_ngram` heads read rows `offsets[h] + mixed mod
// sizes[h]` of the table; a row is `bf16(e4m3(code) · scale)`.
struct Qw4NgramGatherParams {
  const uint32_t* tokens;       // [rows]
  const uint32_t* context;      // [rows, ngram_size − 1]
  const uint8_t* table;         // [table_rows, head_dim] E4M3
  const uint64_t* multipliers;  // [ngram_size]
  const uint64_t* sizes;        // [heads]
  const uint64_t* offsets;      // [heads]
  uint16_t* out;                // [rows, out_stride] BF16
  uint32_t* status;             // QW4_STATUS_BAD_ROW
  uint64_t table_rows;
  uint32_t rows;
  uint32_t ngram_size;
  uint32_t heads_per_ngram;
  uint32_t head_dim;
  uint32_t out_stride;
  uint32_t reset_token;
  float scale;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4NgramGatherParams, 104);
QW_ABI_FIELD(Qw4NgramGatherParams, table_rows, 64);
QW_ABI_FIELD(Qw4NgramGatherParams, rows, 72);
QW_ABI_FIELD(Qw4NgramGatherParams, scale, 96);

// The injection's gate (`ngram::inject` up to `N`), per row and stream `s`:
// `K = zrms(key_s; norm_key)`, `Q = zrms(h_s; norm_query)`,
// `d = bf16(bf16(Σ bf16(K ⊙ Q)) / √hidden)` (the sum in the pinned order),
// `g = bf16(bf16(√bf16(max(|d|, 10⁻⁶))) · sign d)`, `σ = bf16(sigmoid(g))`,
// `G_s = bf16(σ · value)` into `g`, and `N_s = zrms(G_s; norm_conv)` into the
// row's convolution row, `conv[window[r] + dilation · (taps − 1)]`.
struct Qw4NgramGateParams {
  const uint16_t* key;         // [rows, key_stride]: bf16(W_k E), streams · hidden
  const uint16_t* value;       // [rows, value_stride]: bf16(W_v E), hidden
  const uint16_t* h;           // [rows, h_stride]: the streams entering the layer
  const float* norm_key;       // [streams · hidden]
  const float* norm_query;     // [streams · hidden]
  const float* norm_conv;      // [streams · hidden]
  const uint32_t* window;      // [rows]
  uint16_t* g;                 // [rows, g_stride] BF16
  float* conv;                 // [*, streams · hidden]: N rows (BF16 values)
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
  uint32_t key_stride;
  uint32_t value_stride;
  uint32_t h_stride;
  uint32_t g_stride;
  uint32_t taps;
  uint32_t dilation;
  float eps;
};
QW_ABI_STRUCT(Qw4NgramGateParams, 112);
QW_ABI_FIELD(Qw4NgramGateParams, rows, 72);
QW_ABI_FIELD(Qw4NgramGateParams, eps, 108);

// The injection's convolution and add (`ngram::inject` from `N`), per row and
// channel `c`: taps `j = 0 … taps − 1` read `conv[window[r] + dilation · j]`
// (the oldest first, the last the row's own `N`),
// `acc = w_0 · x_0`, then `acc + w_j · x_j`; `C = bf16(silu(bf16(acc)))`;
// `h ← bf16(h + bf16(G + C))`.
struct Qw4NgramInjectParams {
  const float* conv;       // as Qw4NgramGateParams
  const uint32_t* window;  // [rows]
  const float* conv_w;     // [width, taps]
  const uint16_t* g;       // [rows, g_stride]
  uint16_t* h;             // [rows, h_stride], in place
  uint32_t rows;
  uint32_t width;          // streams · hidden
  uint32_t taps;
  uint32_t dilation;
  uint32_t g_stride;
  uint32_t h_stride;
};
QW_ABI_STRUCT(Qw4NgramInjectParams, 64);
QW_ABI_FIELD(Qw4NgramInjectParams, rows, 40);
QW_ABI_FIELD(Qw4NgramInjectParams, h_stride, 60);

// ---- the residual mixer (`mixer::combine`, `mixer::mix`) ----

// The block output's sources for `Qw4MixInParams`: none (the norm alone), a
// BF16 row, or a split GEMM's partial sums (added in split order from the
// first and rounded once).
constexpr uint32_t QW4_MIX_NONE = 0;
constexpr uint32_t QW4_MIX_BF16 = 1;
constexpr uint32_t QW4_MIX_PARTS = 2;

// Per row and stream `s`: with a source, the combine
// `H_s ← bf16(H_s + bf16(y ⊙ β_s))` in place; then, with `hn`, the stream's
// zero-centred RMS norm `Hn_s = zrms(H_s; norm_s)`.
struct Qw4MixInParams {
  uint16_t* h;              // [rows, h_stride]
  const uint16_t* y;        // [rows, y_stride] (QW4_MIX_BF16)
  const float* y_parts;     // [splits][part_rows][hidden] (QW4_MIX_PARTS)
  const uint16_t* beta;     // [rows, beta_stride]: one per stream
  const float* norm;        // [streams · hidden], with `hn`
  uint16_t* hn;             // [rows, hn_stride] or null
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
  uint32_t source;
  uint32_t h_stride;
  uint32_t y_stride;
  uint32_t beta_stride;
  uint32_t hn_stride;
  uint32_t splits;
  uint32_t part_rows;
  float eps;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4MixInParams, 96);
QW_ABI_FIELD(Qw4MixInParams, rows, 48);
QW_ABI_FIELD(Qw4MixInParams, eps, 88);

// The bottleneck's activations from `[bf16(W_down Hn) ‖ bf16(W_inject Hn)]`
// (`rank` then `inject` columns, BF16, or a split GEMM's partial sums added in
// split order from the first and rounded once): `a = bf16(silu(bf16(v / S)))`
// and `β = bf16(2 · bf16(σ(bf16(v / S))))`, `S` the stream count.
struct Qw4MixActParams {
  const uint16_t* x;     // [rows, x_stride] or null
  const float* parts;    // [splits][part_rows][rank + inject] with null `x`
  uint16_t* a;           // [rows, a_stride]
  uint16_t* beta;        // [rows, beta_stride]
  uint32_t rows;
  uint32_t rank;
  uint32_t inject;
  uint32_t streams;
  uint32_t x_stride;
  uint32_t a_stride;
  uint32_t beta_stride;
  uint32_t splits;
  uint32_t part_rows;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4MixActParams, 72);
QW_ABI_FIELD(Qw4MixActParams, rows, 32);
QW_ABI_FIELD(Qw4MixActParams, part_rows, 64);

// A BF16 projection of few rows (`qwen4_skinny.cu`): `D = X · Wᵀ`, each output
// element the f32 sum over its range of K, in K order; the whole K rounded once to
// BF16 (`out_f32` 0), or f32 parts, one array per range (`out_f32` 1).
struct Qw4SkinnyParams {
  const uint16_t* x;  // [rows, k], dense
  const uint16_t* w;  // [n, k], dense
  void* out;          // bf16 [rows, n], or f32 [splits][rows][n]
  uint32_t rows;      // 1 ..= 8
  uint32_t n;
  uint32_t k;         // each range `k / splits`, a multiple of 64
  uint32_t splits;    // 1 unless `out_f32`
  uint32_t out_f32;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4SkinnyParams, 48);
QW_ABI_FIELD(Qw4SkinnyParams, rows, 24);
QW_ABI_FIELD(Qw4SkinnyParams, out_f32, 40);

// The block input: `m = bf16(σ(u))` and `x = bf16(Σ_s bf16(m_s ⊙ Hn_s) / S)`,
// the sum over the streams in the pinned order.
struct Qw4MixOutParams {
  const uint16_t* u;   // [rows, u_stride]: bf16(W_up a), streams · hidden
  const uint16_t* hn;  // [rows, hn_stride]
  uint16_t* x;         // [rows, x_stride]
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
  uint32_t u_stride;
  uint32_t hn_stride;
  uint32_t x_stride;
};
QW_ABI_STRUCT(Qw4MixOutParams, 48);
QW_ABI_FIELD(Qw4MixOutParams, rows, 24);
QW_ABI_FIELD(Qw4MixOutParams, x_stride, 44);

// The mixer's up projection with the activations before it and the block input
// after it (`qwen4_skinny.cu`, up to 8 rows): `act`'s `[a ‖ β]`, β into
// `act.beta`; `u = bf16(W_up a)` on `mma.sync`, `W_up` [streams · hidden, rank]
// dense; then `out`'s block input into `out.x`. `a` and `u` stay in the kernel:
// `act.a` and `out.u` are null.
struct Qw4MixerUpParams {
  Qw4MixActParams act;
  Qw4MixOutParams out;
  const uint16_t* w;
};
QW_ABI_STRUCT(Qw4MixerUpParams, 128);
QW_ABI_FIELD(Qw4MixerUpParams, out, 72);
QW_ABI_FIELD(Qw4MixerUpParams, w, 120);

// ---- the DeltaNet's small kernels (`deltanet::gated_norm_with`, `gates`) ----

// The DeltaNet's gated RMS norm with a sigmoid gate,
// `bf16(bf16(w · bf16(o · r)) · σ(z))`: `QwDnNormParams` (`qwen_abi.cuh`).

// The DeltaNet's BF16 gate parameters widened to what `eidola_qwen_dn_prep`
// reads: `exp_a_log = exp32(A_log)` and `dt_bias` as f32.
struct Qw4DnWidenParams {
  const uint16_t* a_log;    // [heads] BF16
  const uint16_t* dt_bias;  // [heads] BF16
  float* exp_a_log;         // [heads]
  float* dt_bias_f32;       // [heads]
  uint32_t heads;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4DnWidenParams, 40);
QW_ABI_FIELD(Qw4DnWidenParams, heads, 32);

// ---- the DeltaNet's step around its recurrence (`qwen4_dn.cu`) ----

// A copy group (`QwCopyGroup`) of a DeltaNet step: item `i` copies a source
// row to staged row `i` of buffer `staged`. Buffer `half` holds BF16 values,
// a row `stride` values from the next, each copied as its f32 value;
// `QW_COPY_BUFFERS` names none. A source in `staged`, or a buffer or row out
// of range, raises `QW_STATUS_BAD_INDEX` and copies nothing.
struct Qw4DnRows {
  QwCopyGroup g;
  uint32_t half;
  uint32_t stride;
  uint32_t staged;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4DnRows, 184);
QW_ABI_FIELD(Qw4DnRows, half, 168);

// The DeltaNet's per-position work before its recurrence (`deltanet::
// conv_step`, `gates`, `l2_normalise`, `scale_query`): `eidola_qwen_dn_prep`'s
// outputs and the staged rows of `conv` and `ab`. Position `pos`'s taps are
// the sources of `conv`'s items `window[pos] .. window[pos] + 4`, its gates
// the source of `ab`'s item `pos`. `prep.conv_in` and `prep.ab` are unused.
// With `g`, each position's log decays `g` (the exponent `prep.alpha` holds
// the `exp32` of) as well.
struct Qw4DnInParams {
  QwDnPrepParams prep;
  Qw4DnRows conv;
  Qw4DnRows ab;
  uint32_t* status;  // QW_STATUS_BAD_INDEX
  float* g;          // [positions, v_heads], or null
};
QW_ABI_STRUCT(Qw4DnInParams, 496);
QW_ABI_FIELD(Qw4DnInParams, conv, 112);
QW_ABI_FIELD(Qw4DnInParams, ab, 296);
QW_ABI_FIELD(Qw4DnInParams, status, 480);
QW_ABI_FIELD(Qw4DnInParams, g, 488);

// The DeltaNet's work after its recurrence: the copies of `copy`
// (`eidola_qwen_copy_rows`'s) and the gated norm of `norm`'s rows, output
// row `r` normed from row `o_rows[r]` of `norm.o` (which holds `o_count`
// rows; one past them raises `QW_STATUS_BAD_INDEX` and writes nothing).
struct Qw4DnOutParams {
  QwCopyParams copy;
  QwDnNormParams norm;
  const uint32_t* o_rows;  // [norm.rows]
  uint64_t o_count;
};
QW_ABI_STRUCT(Qw4DnOutParams, 592);
QW_ABI_FIELD(Qw4DnOutParams, norm, 520);
QW_ABI_FIELD(Qw4DnOutParams, o_rows, 576);

// The fast profile's DeltaNet recurrence in chunks (`qwen4_dn_chunk.cu`):
// `rec`'s runs, each from its source state, every run starting at a chunk
// boundary (a multiple of `QW4_DN_CHUNK` positions into its sequence), `g`
// the positions' log decays (`Qw4DnInParams::g`); `rec.alpha` is unused. A
// run's states exist at its chunk boundaries only: a state write after a
// count of positions that is not a whole number of chunks, or past the run, or
// a live store, raises `QW_STATUS_BAD_INDEX` and stores nothing.
constexpr uint32_t QW4_DN_CHUNK = 16;
struct Qw4DnChunkParams {
  QwDnRecParams rec;
  const float* g;    // [positions, v_heads]
  uint32_t* status;  // QW_STATUS_BAD_INDEX
};
QW_ABI_STRUCT(Qw4DnChunkParams, 104);
QW_ABI_FIELD(Qw4DnChunkParams, g, 88);
QW_ABI_FIELD(Qw4DnChunkParams, status, 96);

// ---- the logistic functions' device check (`qwen4_fn_probe.cu`) ----

// One sweep of `qwen4_fn_probe`: `fn` (`QW4_FN_SIGMOID`, `QW4_FN_SILU` or
// `QW4_FN_GATE`) over every input, the f32 path at `guard` ulp (0xffffffff:
// the kernels' `kFnGuard`) against the f64 function, or (`QW4_FN_ROUND`, its
// own entry) `round_bf16` against `ds::bf16_round`. `out` is `[mismatches,
// first mismatching input, f64 results or NaN inputs]`, `[0, 0xffffffff, 0]`
// before the sweep; an input is the BF16 bits of `x`, of the gate's `n` above
// `z`'s, or the f32 bits rounded.
// `poison` names an input whose f32 result the sweep flips (0xffffffff none),
// for the check's own test.
struct Qw4FnProbeParams {
  const float* sigma;  // [65536] `ds::sigmoid32` of each BF16, for `QW4_FN_GATE`
  float* table;        // [65536] written by `eidola_qwen4_fn_probe_table`
  uint32_t* out;       // [3]
  uint32_t fn;
  uint32_t guard;
  uint32_t poison;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4FnProbeParams, 40);
QW_ABI_FIELD(Qw4FnProbeParams, fn, 24);
QW_ABI_FIELD(Qw4FnProbeParams, poison, 32);

#define QW4_FN_SIGMOID 0u
#define QW4_FN_SILU 1u
#define QW4_FN_GATE 2u
#define QW4_FN_ROUND 3u
