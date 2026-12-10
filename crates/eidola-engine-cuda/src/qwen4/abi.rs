//! The Qwen4 kernels' parameter structs: `repr(C)` mirrors of `eidola-engine-kernels`'
//! `csrc/qwen4_abi.cuh`, `csrc/qwen4_moe_abi.cuh`, `csrc/qwen4_index_abi.cuh` and
//! `csrc/qwen4_sample_abi.cuh`, which are normative and state what
//! each kernel computes and how its arrays are laid out. A device address is a `u64`.
//! Names are the headers' without their `Qw4` / `QW4_` prefix.
//!
//! Every struct's size, alignment and field offsets are asserted at compile time against
//! the numbers the header asserts.

use crate::deltanet::DnPrepParams;
use crate::qwen::abi::{CopyGroup, CopyParams};

macro_rules! layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {
        const _: () = {
            assert!(std::mem::size_of::<$t>() == $size);
            assert!(std::mem::align_of::<$t>() == 8);
            $(assert!(std::mem::offset_of!($t, $field) == $offset);)*
        };
    };
}

/// Status bit: an n-gram head named a row at or past the table's rows.
pub const STATUS_BAD_ROW: u32 = 0x800;
/// Most tokens an n-gram hashes together.
pub const NGRAM_MAX: u32 = 4;
/// Most residual streams a mixer weighs.
pub const STREAMS_MAX: u32 = 8;
/// Most taps of the n-gram injection's convolution.
pub const TAPS_MAX: u32 = 8;
/// Widest stream the per-stream kernels stage.
pub const HIDDEN_MAX: u32 = 4096;

/// [`MixInParams::source`]: no block output (the norm alone).
pub const MIX_NONE: u32 = 0;
/// [`MixInParams::source`]: the block output as BF16 rows.
pub const MIX_BF16: u32 = 1;
/// [`MixInParams::source`]: a split GEMM's partial sums.
pub const MIX_PARTS: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NgramGatherParams {
    pub tokens: u64,
    pub context: u64,
    pub table: u64,
    pub multipliers: u64,
    pub sizes: u64,
    pub offsets: u64,
    pub out: u64,
    pub status: u64,
    pub table_rows: u64,
    pub rows: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub head_dim: u32,
    pub out_stride: u32,
    pub reset_token: u32,
    pub scale: f32,
    pub reserved: u32,
}
layout!(NgramGatherParams, 104, { table_rows: 64, rows: 72, scale: 96 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NgramGateParams {
    pub key: u64,
    pub value: u64,
    pub h: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub window: u64,
    pub g: u64,
    pub conv: u64,
    pub rows: u32,
    pub streams: u32,
    pub hidden: u32,
    pub key_stride: u32,
    pub value_stride: u32,
    pub h_stride: u32,
    pub g_stride: u32,
    pub taps: u32,
    pub dilation: u32,
    pub eps: f32,
}
layout!(NgramGateParams, 112, { rows: 72, eps: 108 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NgramInjectParams {
    pub conv: u64,
    pub window: u64,
    pub conv_w: u64,
    pub g: u64,
    pub h: u64,
    pub rows: u32,
    pub width: u32,
    pub taps: u32,
    pub dilation: u32,
    pub g_stride: u32,
    pub h_stride: u32,
}
layout!(NgramInjectParams, 64, { rows: 40, h_stride: 60 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MixInParams {
    pub h: u64,
    pub y: u64,
    pub y_parts: u64,
    pub beta: u64,
    pub norm: u64,
    pub hn: u64,
    pub rows: u32,
    pub streams: u32,
    pub hidden: u32,
    pub source: u32,
    pub h_stride: u32,
    pub y_stride: u32,
    pub beta_stride: u32,
    pub hn_stride: u32,
    pub splits: u32,
    pub part_rows: u32,
    pub eps: f32,
    pub reserved: u32,
}
layout!(MixInParams, 96, { rows: 48, eps: 88 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MixActParams {
    pub x: u64,
    pub parts: u64,
    pub a: u64,
    pub beta: u64,
    pub rows: u32,
    pub rank: u32,
    pub inject: u32,
    pub streams: u32,
    pub x_stride: u32,
    pub a_stride: u32,
    pub beta_stride: u32,
    pub splits: u32,
    pub part_rows: u32,
    pub reserved: u32,
}
layout!(MixActParams, 72, { rows: 32, part_rows: 64 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MixOutParams {
    pub u: u64,
    pub hn: u64,
    pub x: u64,
    pub rows: u32,
    pub streams: u32,
    pub hidden: u32,
    pub u_stride: u32,
    pub hn_stride: u32,
    pub x_stride: u32,
}
layout!(MixOutParams, 48, { rows: 24, x_stride: 44 });

/// The mixer's up projection with its activations before it and its block input after
/// it, on `mma.sync` (`Qw4MixerUpParams`, `qwen4_skinny`): `act`'s β into `act.beta`,
/// `out`'s block input into `out.x`, from `act`'s inputs, the up weight `w` and `out.hn`.
/// `a` and `u` stay in the kernel: `act.a` and `out.u` are null.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MixerUpParams {
    pub act: MixActParams,
    pub out: MixOutParams,
    pub w: u64,
}
layout!(MixerUpParams, 128, { out: 72, w: 120 });

/// A BF16 projection of up to 8 rows on `mma.sync` (`Qw4SkinnyParams`, `qwen4_skinny`):
/// BF16 rows of the whole K's sum (`out_f32` 0), or one f32 array per range of K.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinnyParams {
    pub x: u64,
    pub w: u64,
    pub out: u64,
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub splits: u32,
    pub out_f32: u32,
    pub reserved: u32,
}
layout!(SkinnyParams, 48, { rows: 24, out_f32: 40 });

/// Most 128-wide blocks of K [`MoeNarrowParams`]'s GEMM takes: two accumulators of each
/// block's 16-column product fill the tensor memory.
pub const NARROW_K_BLOCKS_MAX: u32 = 16;

/// The expert GEMM at up to 16 rows an expert (`Qw4MoeNarrowParams`,
/// `qwen4_moe_narrow`): [`GroupGemm`]'s operands, the permutation's `ends`, and TMA
/// descriptors over the weights (`[experts · n, k]` bytes) and the activations
/// (`[m_pad, k]`); the launch's `ctas` blocks take the `slots · n / 128` tiles in turn.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeNarrowParams {
    pub w_map: [u8; 128],
    pub a_map: [u8; 128],
    pub w_scales: u64,
    pub a_scales: u64,
    pub out: u64,
    pub ends: u64,
    pub status: u64,
    pub n: u32,
    pub k: u32,
    pub out_stride: u32,
    pub m_pad: u32,
    pub experts: u32,
    pub slots: u32,
    pub ctas: u32,
}
const _: () = {
    assert!(std::mem::size_of::<MoeNarrowParams>() == 384);
    assert!(std::mem::align_of::<MoeNarrowParams>() == 64);
    assert!(std::mem::offset_of!(MoeNarrowParams, w_scales) == 256);
    assert!(std::mem::offset_of!(MoeNarrowParams, n) == 296);
    assert!(std::mem::offset_of!(MoeNarrowParams, slots) == 316);
    assert!(std::mem::offset_of!(MoeNarrowParams, ctas) == 320);
};

/// The DeltaNet's gated norm (`QwDnNormParams`, which `eidola_qwen4_dn_norm` takes with
/// a sigmoid gate in place of SiLU).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DnNormParams {
    pub o: u64,
    pub z: u64,
    pub weight: u64,
    pub out: u64,
    pub rows: u32,
    pub v_heads: u32,
    pub v_dim: u32,
    pub z_stride: u32,
    pub eps: f32,
    pub reserved: u32,
}
layout!(DnNormParams, 56, { rows: 32, eps: 48 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnWidenParams {
    pub a_log: u64,
    pub dt_bias: u64,
    pub exp_a_log: u64,
    pub dt_bias_f32: u64,
    pub heads: u32,
    pub reserved: u32,
}
layout!(DnWidenParams, 40, { heads: 32 });

/// A copy group of a DeltaNet step (`Qw4DnRows`): item `i` copies its source row to
/// staged row `i` of buffer `staged`; buffer `half` holds BF16 rows `stride` values apart,
/// copied as f32 ([`COPY_BUFFERS`](crate::qwen::abi::COPY_BUFFERS):
/// none). A staged source raises the bad-index status.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnRows {
    pub g: CopyGroup,
    pub half: u32,
    pub stride: u32,
    pub staged: u32,
    pub reserved: u32,
}
layout!(DnRows, 184, { half: 168 });

/// The DeltaNet's per-position work before its recurrence (`Qw4DnInParams`,
/// `qwen4_dn`): `prep`'s outputs from the sources of `conv`'s and `ab`'s items, and their
/// staged rows. `prep.conv_in` and `prep.ab` are unused.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnInParams {
    pub prep: DnPrepParams,
    pub conv: DnRows,
    pub ab: DnRows,
    pub status: u64,
}
layout!(DnInParams, 488, { conv: 112, ab: 296, status: 480 });

/// The DeltaNet's work after its recurrence (`Qw4DnOutParams`, `qwen4_dn`): `copy`'s
/// copies, and the gated norm of output row `r` from row `o_rows[r]` of `norm.o`, which
/// holds `o_count` rows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DnOutParams {
    pub copy: CopyParams,
    pub norm: DnNormParams,
    pub o_rows: u64,
    pub o_count: u64,
}
layout!(DnOutParams, 592, { norm: 520, o_rows: 576 });

/// Status bit: a pair placed at or past `m_pad`.
pub const STATUS_BAD_PAIR: u32 = 0x1000;
/// Most experts a router scores.
pub const EXPERTS_MAX: u32 = 256;
/// Most experts a router picks a token.
pub const TOP_K_MAX: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteParams {
    pub logits: u64,
    pub experts: u64,
    pub weights: u64,
    pub rows: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub logits_stride: u32,
    pub norm_topk: u32,
    pub reserved: u32,
}
layout!(RouteParams, 48, { rows: 24, norm_topk: 40 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuantGatherParams {
    pub x: u64,
    pub row_of: u64,
    pub codes: u64,
    pub scales: u64,
    pub status: u64,
    pub rows: u32,
    pub k: u32,
    pub top_k: u32,
    pub x_stride: u32,
    pub m_pad: u32,
    pub reserved: u32,
}
layout!(QuantGatherParams, 64, { rows: 40, m_pad: 56 });

/// Stable placement into padded expert runs and input quantisation in one launch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PermuteGatherParams {
    pub gather: QuantGatherParams,
    pub experts: u64,
    pub ends: u64,
}
layout!(PermuteGatherParams, 80, { gather: 0, experts: 64, ends: 72 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwigluQuantParams {
    pub gu: u64,
    pub row_of: u64,
    pub codes: u64,
    pub scales: u64,
    pub status: u64,
    pub pairs: u32,
    pub inter: u32,
    pub gu_stride: u32,
    pub m_pad: u32,
}
layout!(SwigluQuantParams, 56, { pairs: 40, m_pad: 52 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lin8ExpertParams {
    pub a: u64,
    pub a_scales: u64,
    pub w: u64,
    pub w_scales: u64,
    pub row_of: u64,
    pub experts: u64,
    pub out: u64,
    pub status: u64,
    pub pairs: u32,
    pub n: u32,
    pub k: u32,
    pub m_pad: u32,
    pub out_stride: u32,
    pub num_experts: u32,
}
layout!(Lin8ExpertParams, 88, { pairs: 64, num_experts: 84 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoeFinalizeParams {
    pub h: u64,
    pub y: u64,
    pub row_of: u64,
    pub weights: u64,
    pub z: u64,
    pub gate: u64,
    pub beta: u64,
    pub norm: u64,
    pub hn: u64,
    pub status: u64,
    pub rows: u32,
    pub streams: u32,
    pub hidden: u32,
    pub top_k: u32,
    pub h_stride: u32,
    pub y_stride: u32,
    pub z_stride: u32,
    pub gate_stride: u32,
    pub beta_stride: u32,
    pub hn_stride: u32,
    pub m_pad: u32,
    pub eps: f32,
}
layout!(MoeFinalizeParams, 128, { rows: 80, eps: 124 });

/// Status bit: an expert's run of rows the permutation's layout cannot place.
pub const STATUS_BAD_GROUPS: u32 = 0x4000;
/// Most GEMMs one [`MoeGroupsParams`] launch writes the arrays of.
pub const GROUP_GEMMS_MAX: usize = 2;

/// One GEMM of [`MoeGroupsParams`]: the operands its per-group arrays point into.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupGemm {
    pub w: u64,
    pub w_scales: u64,
    pub a: u64,
    pub a_scales: u64,
    pub out: u64,
    pub arrays: u64,
    pub n: u32,
    pub k: u32,
    pub out_stride: u32,
    pub reserved: u32,
}
layout!(GroupGemm, 64, { n: 48 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeGroupsParams {
    pub ends: u64,
    pub status: u64,
    pub gemm: [GroupGemm; GROUP_GEMMS_MAX],
    pub experts: u32,
    pub m_pad: u32,
    pub gemms: u32,
    pub reserved: u32,
}
layout!(MoeGroupsParams, 160, { gemm: 16, experts: 144 });

/// [`QuantGatherParams`] and [`MoeGroupsParams`] in one launch: what each writes alone.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatherGroupsParams {
    pub gather: QuantGatherParams,
    pub groups: MoeGroupsParams,
}
layout!(GatherGroupsParams, 224, { gather: 0, groups: 64 });

/// The router's logits by the skinny GEMM and the router over them in one launch
/// (`eidola_qwen4_skinny_route`): `gemm` writes the BF16 logits `route` reads; `done` is
/// a word zero before the launch and zero after it, the blocks' count of those finished.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinnyRouteParams {
    pub gemm: SkinnyParams,
    pub route: RouteParams,
    pub done: u64,
    pub reserved: u64,
}
layout!(SkinnyRouteParams, 112, { gemm: 0, route: 48, done: 96 });

/// Status bit: an indexer row's block unmapped, or its score or list row too short.
pub const STATUS_BAD_INDEX: u32 = 0x2000;
/// Most index heads, the widest index head, and most positions a group compresses.
pub const INDEX_HEADS_MAX: u32 = 16;
pub const INDEX_DIM_MAX: u32 = 128;
pub const INDEX_GROUP_MAX: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndexKeyParams {
    pub raw: u64,
    pub x: u64,
    pub tables: u64,
    pub positions: u64,
    pub norm: u64,
    pub rope_cos: u64,
    pub rope_sin: u64,
    pub status: u64,
    pub rows: u32,
    pub dim: u32,
    pub raw_stride: u32,
    pub table_stride: u32,
    pub layer: u32,
    pub layers: u32,
    pub block_size: u32,
    pub group: u32,
    pub rotary: u32,
    pub eps: f32,
    /// `[rows]`: each row's table, a row of `tables`.
    pub row_table: u64,
}
layout!(IndexKeyParams, 112, { rows: 64, eps: 100, row_table: 104 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IndexScoreParams {
    pub q: u64,
    pub x: u64,
    pub tables: u64,
    pub positions: u64,
    pub scores: u64,
    pub status: u64,
    pub rows: u32,
    pub heads: u32,
    pub dim: u32,
    pub q_stride: u32,
    pub table_stride: u32,
    pub layer: u32,
    pub layers: u32,
    pub block_size: u32,
    pub group: u32,
    pub score_stride: u32,
    pub root: f32,
    /// Rows whose complete groups fit it (dense rows) are not scored: the selection
    /// takes their groups without reading a score. 0 scores every row with a group.
    pub budget: u32,
    /// `[rows]`: each row's table, a row of `tables`.
    pub row_table: u64,
}
layout!(IndexScoreParams, 104, { rows: 48, root: 88, row_table: 96 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexSelectParams {
    pub scores: u64,
    pub positions: u64,
    pub groups: u64,
    pub counts: u64,
    pub status: u64,
    pub rows: u32,
    pub group: u32,
    pub budget: u32,
    pub score_stride: u32,
    pub list_stride: u32,
    pub reserved: u32,
}
layout!(IndexSelectParams, 64, { rows: 40, list_stride: 56 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListPagesParams {
    pub groups: u64,
    pub counts: u64,
    pub positions: u64,
    pub tables: u64,
    pub indptr: u64,
    pub indices: u64,
    pub rows: u32,
    pub list_stride: u32,
    pub table_stride: u32,
    pub group: u32,
    pub key_off: u32,
    pub page_size: u32,
    pub block_size: u32,
    pub layers: u32,
    pub status: u64,
    /// `[rows]`: each row's table, a row of `tables`.
    pub row_table: u64,
}
layout!(ListPagesParams, 96, { rows: 48, status: 80, row_table: 88 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttendPagesParams {
    pub q: u64,
    pub o: u64,
    pub k_base: u64,
    pub v_base: u64,
    pub indptr: u64,
    pub indices: u64,
    pub last_page_len: u64,
    pub scores: u64,
    pub status: u64,
    pub pool_rows: u64,
    pub rows: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub k_page_stride: u32,
    pub v_page_stride: u32,
    pub page_size: u32,
    pub list_cap: u32,
    pub scale: f32,
    pub reserved: u32,
}
layout!(AttendPagesParams, 120, { pool_rows: 72, rows: 80, scale: 112 });

/// One sweep of `qwen4_fn_probe` (`Qw4FnProbeParams`): the logistic functions' f32 path
/// against the f64 functions over every input ([`super::fn_probe`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnProbeParams {
    /// `[65536]`: `ds::sigmoid32` of each BF16, the gate's sweep's `σ(z)`.
    pub sigma: u64,
    /// `[65536]`: written by the table entry.
    pub table: u64,
    /// `[3]`: mismatches, the first mismatching input, f64 results.
    pub out: u64,
    pub function: u32,
    /// Ulp from a BF16 midpoint the f32 path leaves to the f64 function; `u32::MAX` the
    /// kernels' own.
    pub guard: u32,
    /// The input whose f32 result the sweep flips; `u32::MAX` none.
    pub poison: u32,
    pub reserved: u32,
}
layout!(FnProbeParams, 40, { function: 24, poison: 32 });

/// The most ids a row of the fast sampler's sums cover (`QW4_SAMPLE_MAX_VOCAB`).
pub const SAMPLE_MAX_VOCAB: u32 = 262_144;

/// `csrc/qwen4_sample_abi.cuh`'s `Qw4SampleParams`: the fast sampler over two sets of
/// rows (`crate::sampler::SampleRow`s), each row's token into its set's `tokens`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleParams {
    pub logits: u64,
    pub rows: [u64; 2],
    pub tokens: [u64; 2],
    pub status: u64,
    /// Elements.
    pub logits_stride: u64,
    /// The sampleable vocabulary.
    pub n: u32,
    pub num_rows: [u32; 2],
    pub reserved: u32,
}
layout!(SampleParams, 72, { rows: 8, tokens: 24, status: 40, logits_stride: 48, n: 56, num_rows: 60 });

/// `csrc/qwen4_sample_abi.cuh`'s `Qw4SampleDecideParams`: coupled acceptance over the
/// target rows' samples.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleDecideParams {
    pub tokens: u64,
    pub target_row: u64,
    pub draft_row: u64,
    pub num_drafts: u64,
    pub drafts: u64,
    pub out: u64,
    pub counts: u64,
    pub status: u64,
    pub n: u32,
    pub draft_step: u32,
    pub stride: u32,
    pub rows: u32,
}
layout!(SampleDecideParams, 80, { status: 56, n: 64, rows: 76 });
