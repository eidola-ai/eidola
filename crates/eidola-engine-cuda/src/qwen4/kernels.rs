//! The Qwen4 kernel families' grids and their launches on a device.
//!
//! Every family's `*_grid` function checks the struct's counts and widths against what its
//! kernel body is written for and returns the grid: a pure function of the row count and
//! the widths, tested without a device. The host check (`tests/qwen4_kernels_host.rs`)
//! runs the bodies over the same grids. A launch over no rows launches nothing. Every
//! launch is a programmatic dependent launch ([`Kernel::launch_dependent`]).

use super::abi::*;
use crate::deltanet::{DnRecParams, dn_rec_grid};
use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result};

fn refuse(what: &str) -> CudaError {
    CudaError::new(format!("qwen4 kernel: {what}"))
}

fn ensure(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(refuse(what)) }
}

/// The driver's grid limits in x and y.
const MAX_GRID_X: u32 = 0x7fff_ffff;
const MAX_GRID_Y: u32 = 65_535;

/// Threads of an element-wise block (`kElementThreads`), of a small block
/// (`kBlockThreads`), and of a per-stream block (`kUnitThreads`).
pub const ELEMENT_THREADS: u32 = 256;
pub const BLOCK_THREADS: u32 = 128;
pub const UNIT_THREADS: u32 = 256;
/// Heads the gated norm takes a CTA, a warp each, and the widest head it stages.
const DN_NORM_ITEMS: u32 = BLOCK_THREADS / 32;
const DN_NORM_MAX: u32 = BLOCK_THREADS;

fn rows_grid(x: u32, rows: u32) -> Result<[u32; 3]> {
    ensure(rows <= MAX_GRID_Y, "rows past the grid's y limit")?;
    Ok([x.max(1), rows, 1])
}

fn items_grid(items: u64, per: u32, what: &str) -> Result<[u32; 3]> {
    let x = u32::try_from(items.div_ceil(u64::from(per)))
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse(what))?;
    Ok([x.max(1), 1, 1])
}

fn eps_ok(eps: f32) -> bool {
    eps.is_finite() && eps > 0.0
}

fn width(streams: u32, hidden: u32, what: &str) -> Result<u32> {
    ensure(
        (1..=STREAMS_MAX).contains(&streams) && (1..=HIDDEN_MAX).contains(&hidden),
        what,
    )?;
    Ok(streams * hidden)
}

pub fn ngram_gather_grid(p: &NgramGatherParams) -> Result<[u32; 3]> {
    ensure(
        p.tokens != 0
            && p.table != 0
            && p.multipliers != 0
            && p.sizes != 0
            && p.offsets != 0
            && p.out != 0
            && p.status != 0,
        "ngram gather: null",
    )?;
    ensure(
        p.ngram_size >= 2 && p.ngram_size <= NGRAM_MAX && p.context != 0,
        "ngram gather: order",
    )?;
    ensure(
        p.heads_per_ngram > 0 && p.head_dim > 0 && p.reserved == 0,
        "ngram gather: heads",
    )?;
    let width = (p.ngram_size - 1)
        .checked_mul(p.heads_per_ngram)
        .and_then(|h| h.checked_mul(p.head_dim))
        .ok_or_else(|| refuse("ngram gather: width"))?;
    ensure(p.out_stride >= width, "ngram gather: stride")?;
    ensure(p.scale.is_finite(), "ngram gather: scale")?;
    rows_grid(width.div_ceil(ELEMENT_THREADS), p.rows)
}

pub fn ngram_gate_grid(p: &NgramGateParams) -> Result<[u32; 3]> {
    ensure(
        p.key != 0
            && p.value != 0
            && p.h != 0
            && p.norm_key != 0
            && p.norm_query != 0
            && p.norm_conv != 0
            && p.window != 0
            && p.g != 0
            && p.conv != 0,
        "ngram gate: null",
    )?;
    let w = width(p.streams, p.hidden, "ngram gate: widths")?;
    ensure(
        p.key_stride >= w && p.h_stride >= w && p.g_stride >= w && p.value_stride >= p.hidden,
        "ngram gate: strides",
    )?;
    ensure(ngram_taps_ok(p.taps, p.dilation), "ngram gate: taps")?;
    ensure(eps_ok(p.eps), "ngram gate: epsilon")?;
    rows_grid(p.streams, p.rows)
}

pub fn ngram_inject_grid(p: &NgramInjectParams) -> Result<[u32; 3]> {
    ensure(
        p.conv != 0 && p.window != 0 && p.conv_w != 0 && p.g != 0 && p.h != 0,
        "ngram inject: null",
    )?;
    ensure(
        p.width > 0 && p.g_stride >= p.width && p.h_stride >= p.width,
        "ngram inject: strides",
    )?;
    ensure(ngram_taps_ok(p.taps, p.dilation), "ngram inject: taps")?;
    rows_grid(p.width.div_ceil(ELEMENT_THREADS), p.rows)
}

fn ngram_taps_ok(taps: u32, dilation: u32) -> bool {
    // The gate computes the last tap's offset in u32; both stages share this window.
    (1..=TAPS_MAX).contains(&taps)
        && dilation > 0
        && u64::from(dilation) * u64::from(taps - 1) <= u64::from(u32::MAX)
}

/// (row, stream) items of a block of the many-row form (`kMixRowsItems`).
const MIX_IN_ROWS_ITEMS: u32 = BLOCK_THREADS / 16;

/// The block form's grid of the residual combine and norm: (streams, rows).
pub fn mix_in_grid(p: &MixInParams) -> Result<[u32; 3]> {
    ensure(p.h != 0, "mix in: null")?;
    let w = width(p.streams, p.hidden, "mix in: widths")?;
    ensure(p.h_stride >= w && p.reserved == 0, "mix in: strides")?;
    match p.source {
        MIX_NONE => {}
        MIX_BF16 => ensure(
            p.y != 0 && p.y_stride >= p.hidden,
            "mix in: block output rows",
        )?,
        MIX_PARTS => ensure(
            p.y_parts != 0 && p.splits > 0 && p.part_rows >= p.rows,
            "mix in: partial sums",
        )?,
        _ => return Err(refuse("mix in: source")),
    }
    if p.source != MIX_NONE {
        ensure(
            p.beta != 0 && p.beta_stride >= p.streams,
            "mix in: stream weights",
        )?;
    }
    if p.hn != 0 {
        ensure(
            p.norm != 0 && p.hn_stride >= w && eps_ok(p.eps),
            "mix in: norm",
        )?;
    } else {
        ensure(p.source != MIX_NONE, "mix in: nothing to do")?;
    }
    rows_grid(p.streams, p.rows)
}

/// The many-row form's grid of the residual combine and norm: ⌈rows · streams / 8⌉.
pub fn mix_in_rows_grid(p: &MixInParams) -> Result<[u32; 3]> {
    mix_in_grid(p)?;
    items_grid(
        u64::from(p.rows) * u64::from(p.streams),
        MIX_IN_ROWS_ITEMS,
        "mix in rows: blocks",
    )
}

/// Threads of a block of the vector forms of the residual combine and of the MoE
/// finalize (`kVecThreads`): a block a row, eight elements a thread.
pub const VEC_THREADS: u32 = 256;

/// The vector form's grid of the residual combine and norm: a block a row.
pub fn mix_in_vec_grid(p: &MixInParams) -> Result<[u32; 3]> {
    mix_in_grid(p)?;
    items_grid(u64::from(p.rows), 1, "mix in vec: blocks")
}

pub fn mix_act_grid(p: &MixActParams) -> Result<[u32; 3]> {
    // The final mixers have no injection: no β columns and no β output.
    ensure(p.a != 0 && (p.inject == 0 || p.beta != 0), "mix act: null")?;
    ensure(
        (1..=STREAMS_MAX).contains(&p.streams) && p.rank > 0,
        "mix act: widths",
    )?;
    let width = p
        .rank
        .checked_add(p.inject)
        .ok_or_else(|| refuse("mix act: width"))?;
    if p.x != 0 {
        ensure(p.x_stride >= width, "mix act: stride")?;
    } else {
        ensure(
            p.parts != 0 && p.splits > 0 && p.part_rows >= p.rows,
            "mix act: partial sums",
        )?;
    }
    ensure(
        p.a_stride >= p.rank && p.beta_stride >= p.inject && p.reserved == 0,
        "mix act: strides",
    )?;
    if p.rows <= 128 {
        rows_grid(width.div_ceil(ELEMENT_THREADS), p.rows)
    } else {
        items_grid(
            u64::from(width) * u64::from(p.rows),
            ELEMENT_THREADS,
            "mix act: blocks",
        )
    }
}

pub fn mix_out_grid(p: &MixOutParams) -> Result<[u32; 3]> {
    ensure(p.u != 0 && p.hn != 0 && p.x != 0, "mix out: null")?;
    let w = width(p.streams, p.hidden, "mix out: widths")?;
    ensure(
        p.u_stride >= w && p.hn_stride >= w && p.x_stride >= p.hidden,
        "mix out: strides",
    )?;
    let piece = if p.rows > 128 && p.streams == 4 { 4 } else { 1 };
    rows_grid(p.hidden.div_ceil(ELEMENT_THREADS * piece), p.rows)
}

pub fn dn_norm_grid(p: &DnNormParams) -> Result<[u32; 3]> {
    ensure(
        p.o != 0 && p.z != 0 && p.weight != 0 && p.out != 0,
        "dn norm: null",
    )?;
    ensure(
        p.v_heads > 0
            && (1..=DN_NORM_MAX).contains(&p.v_dim)
            && u64::from(p.z_stride) >= u64::from(p.v_heads) * u64::from(p.v_dim),
        "dn norm: widths",
    )?;
    ensure(eps_ok(p.eps) && p.reserved == 0, "dn norm: epsilon")?;
    items_grid(
        u64::from(p.v_heads) * u64::from(p.rows),
        DN_NORM_ITEMS,
        "dn norm: heads",
    )
}

pub fn dn_widen_grid(p: &DnWidenParams) -> Result<[u32; 3]> {
    ensure(
        p.a_log != 0 && p.dt_bias != 0 && p.exp_a_log != 0 && p.dt_bias_f32 != 0,
        "dn widen: null",
    )?;
    ensure(p.reserved == 0, "dn widen: reserved")?;
    items_grid(u64::from(p.heads), BLOCK_THREADS, "dn widen: heads")
}

/// Warps of a CTA of the per-block quantisers, a (row, 128-block) each.
const QUANT_WARPS: u32 = BLOCK_THREADS / 32;
/// Pairs a thread of the expert GEMM takes (`kExpertPairs`).
const EXPERT_PAIRS: u32 = 8;
const BLOCK: u32 = 128;

/// Threads of the router's block, a row's.
const ROUTE_THREADS: u32 = 256;

pub fn route_grid(p: &RouteParams) -> Result<[u32; 3]> {
    ensure(
        p.logits != 0 && p.experts != 0 && p.weights != 0,
        "route: null",
    )?;
    ensure(
        (1..=EXPERTS_MAX).contains(&p.num_experts)
            && (1..=TOP_K_MAX.min(p.num_experts)).contains(&p.top_k),
        "route: experts",
    )?;
    ensure(
        p.logits_stride >= p.num_experts && p.norm_topk <= 1 && p.reserved == 0,
        "route: stride",
    )?;
    items_grid(u64::from(p.rows), 1, "route: rows")
}

pub fn quant_gather_grid(p: &QuantGatherParams) -> Result<[u32; 3]> {
    ensure(
        p.x != 0 && p.row_of != 0 && p.codes != 0 && p.scales != 0 && p.status != 0,
        "quant gather: null",
    )?;
    ensure(
        p.k > 0 && p.k.is_multiple_of(BLOCK) && p.x_stride >= p.k,
        "quant gather: whole 128-blocks",
    )?;
    ensure(
        p.x.is_multiple_of(8) && p.x_stride.is_multiple_of(4) && p.codes.is_multiple_of(4),
        "quant gather: a lane's 8-byte load and 4-byte store aligned",
    )?;
    ensure(
        (1..=TOP_K_MAX).contains(&p.top_k) && p.m_pad > 0 && p.reserved == 0,
        "quant gather: pairs",
    )?;
    items_grid(
        u64::from(p.rows) * u64::from(p.k / BLOCK),
        QUANT_WARPS,
        "quant gather: blocks",
    )
}

pub fn permute_gather_grid(p: &PermuteGatherParams) -> Result<[u32; 3]> {
    let grid = quant_gather_grid(&p.gather)?;
    ensure(p.experts != 0 && p.ends != 0, "permute gather: null")?;
    ensure(
        u64::from(p.gather.rows) * u64::from(p.gather.top_k) <= 128,
        "permute gather: at most 128 pairs",
    )?;
    ensure(
        u64::from(p.gather.m_pad) >= u64::from(p.gather.rows) * u64::from(p.gather.top_k) * 128,
        "permute gather: padded expert rows",
    )?;
    Ok(grid)
}

pub fn swiglu_quant_grid(p: &SwigluQuantParams) -> Result<[u32; 3]> {
    ensure(
        p.gu != 0 && p.row_of != 0 && p.codes != 0 && p.scales != 0 && p.status != 0,
        "swiglu quant: null",
    )?;
    ensure(
        p.inter > 0
            && p.inter.is_multiple_of(BLOCK)
            && u64::from(p.gu_stride) >= 2 * u64::from(p.inter),
        "swiglu quant: whole 128-blocks",
    )?;
    ensure(
        p.codes.is_multiple_of(4),
        "swiglu quant: a lane's 4-byte store aligned",
    )?;
    ensure(p.m_pad > 0, "swiglu quant: rows")?;
    items_grid(
        u64::from(p.pairs) * u64::from(p.inter / BLOCK),
        QUANT_WARPS,
        "swiglu quant: blocks",
    )
}

pub fn lin8_expert_grid(p: &Lin8ExpertParams) -> Result<[u32; 3]> {
    ensure(
        p.a != 0
            && p.a_scales != 0
            && p.w != 0
            && p.w_scales != 0
            && p.row_of != 0
            && p.experts != 0
            && p.out != 0
            && p.status != 0,
        "lin8 expert: null",
    )?;
    ensure(
        p.n > 0
            && p.k > 0
            && p.n.is_multiple_of(BLOCK)
            && p.k.is_multiple_of(BLOCK)
            && p.out_stride >= p.n,
        "lin8 expert: whole 128-blocks",
    )?;
    ensure(p.m_pad > 0 && p.num_experts > 0, "lin8 expert: rows")?;
    rows_grid(p.n / BLOCK, p.pairs.div_ceil(EXPERT_PAIRS))
}

/// The checks `GroupArrays::write` makes of each group (`Group::check`), and the
/// arrays' 16-byte alignment the kernel's 8-byte stores need.
fn group_gemm_ok(g: &GroupGemm) -> bool {
    [g.w, g.w_scales, g.a, g.a_scales, g.out, g.arrays]
        .iter()
        .all(|&a| a != 0)
        && g.n > 0
        && g.n.is_multiple_of(16)
        && g.k > 0
        && g.k.is_multiple_of(BLOCK)
        && g.out_stride >= g.n
        && g.out_stride.is_multiple_of(8)
        && g.a.is_multiple_of(16)
        && g.w.is_multiple_of(16)
        && g.out.is_multiple_of(16)
        && g.a_scales.is_multiple_of(4)
        && g.w_scales.is_multiple_of(4)
        && g.arrays.is_multiple_of(16)
        && g.reserved == 0
}

pub fn moe_groups_grid(p: &MoeGroupsParams) -> Result<[u32; 3]> {
    ensure(p.ends != 0 && p.status != 0, "moe groups: null")?;
    let used = usize::try_from(p.gemms).unwrap_or(usize::MAX);
    ensure(
        (1..=GROUP_GEMMS_MAX).contains(&used) && p.reserved == 0,
        "moe groups: gemms",
    )?;
    ensure(
        p.gemm[..used].iter().all(group_gemm_ok)
            && p.gemm[used..].iter().all(|g| *g == GroupGemm::default()),
        "moe groups: a GEMM the grouped kernel cannot run",
    )?;
    ensure(p.m_pad > 0, "moe groups: rows")?;
    let [x, ..] = items_grid(u64::from(p.experts), BLOCK_THREADS, "moe groups: experts")?;
    Ok([x, p.gemms, 1])
}

/// [`quant_gather_grid`]'s blocks, then [`moe_groups_grid`]'s, numbered GEMM by GEMM,
/// in one row; a quantiser over no rows launches only the arrays' blocks.
pub fn quant_gather_groups_grid(p: &GatherGroupsParams) -> Result<[u32; 3]> {
    quant_gather_grid(&p.gather)?;
    let [per, gemms, _] = moe_groups_grid(&p.groups)?;
    let gather =
        (u64::from(p.gather.rows) * u64::from(p.gather.k / BLOCK)).div_ceil(u64::from(QUANT_WARPS));
    let x = u32::try_from(gather + u64::from(per) * u64::from(gemms))
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse("quant gather groups: blocks"))?;
    Ok([x, 1, 1])
}

/// Threads of a block of the MoE finalize's cluster form (`kFinalizeThreads`).
const FINALIZE_THREADS: u32 = 256;
/// Blocks of the cluster a row of the MoE finalize takes (`kFinalizeCluster`).
const FINALIZE_CLUSTER: u32 = 4;

pub fn moe_finalize_grid(p: &MoeFinalizeParams) -> Result<[u32; 3]> {
    ensure(
        p.h != 0
            && p.y != 0
            && p.row_of != 0
            && p.weights != 0
            && p.z != 0
            && p.gate != 0
            && p.beta != 0
            && p.status != 0,
        "moe finalize: null",
    )?;
    let w = width(p.streams, p.hidden, "moe finalize: widths")?;
    ensure(
        p.h_stride >= w
            && p.y_stride >= p.hidden
            && p.z_stride >= p.hidden
            && p.gate_stride >= 1
            && p.beta_stride >= p.streams,
        "moe finalize: strides",
    )?;
    ensure(
        (1..=TOP_K_MAX).contains(&p.top_k) && p.m_pad > 0,
        "moe finalize: pairs",
    )?;
    if p.hn != 0 {
        ensure(
            p.norm != 0 && p.hn_stride >= w && eps_ok(p.eps),
            "moe finalize: norm",
        )?;
    }
    rows_grid(FINALIZE_CLUSTER, p.rows)
}

/// Threads of the many-row form's block (`kFinalizeRowsThreads`).
const FINALIZE_ROWS_THREADS: u32 = BLOCK_THREADS;

/// The many-row form's grid of the MoE finalize: a block a row.
pub fn moe_finalize_rows_grid(p: &MoeFinalizeParams) -> Result<[u32; 3]> {
    moe_finalize_grid(p)?;
    items_grid(u64::from(p.rows), 1, "moe finalize rows: blocks")
}

/// The vector form's grid of the MoE finalize: a block a row.
pub fn moe_finalize_vec_grid(p: &MoeFinalizeParams) -> Result<[u32; 3]> {
    moe_finalize_grid(p)?;
    items_grid(u64::from(p.rows), 1, "moe finalize vec: blocks")
}

/// Threads of the indexer's selection block (`kSelectThreads`).
pub const SELECT_THREADS: u32 = 512;

/// The X region's geometry, shared by the indexer's kernels.
fn index_region(dim: u32, group: u32, block_size: u32, layer: u32, layers: u32) -> bool {
    (1..=INDEX_DIM_MAX).contains(&dim)
        && (1..=INDEX_GROUP_MAX).contains(&group)
        && block_size > 0
        && block_size.is_multiple_of(group)
        && layer < layers
}

fn index_key_ok(p: &IndexKeyParams, what: &str) -> Result<()> {
    ensure(
        p.raw != 0
            && p.x != 0
            && p.tables != 0
            && p.row_table != 0
            && p.positions != 0
            && p.norm != 0
            && p.rope_cos != 0
            && p.rope_sin != 0
            && p.status != 0,
        what,
    )?;
    ensure(
        index_region(p.dim, p.group, p.block_size, p.layer, p.layers)
            && p.raw_stride >= p.dim
            && p.table_stride > 0
            && p.rotary.is_multiple_of(2)
            && p.rotary <= p.dim
            && eps_ok(p.eps),
        what,
    )
}

pub fn index_raw_grid(p: &IndexKeyParams) -> Result<[u32; 3]> {
    index_key_ok(p, "index raw: geometry")?;
    rows_grid(p.dim.div_ceil(BLOCK_THREADS), p.rows)
}

pub fn index_compress_grid(p: &IndexKeyParams) -> Result<[u32; 3]> {
    index_key_ok(p, "index compress: geometry")?;
    rows_grid(p.rows, 1)
}

pub fn index_score_grid(p: &IndexScoreParams) -> Result<[u32; 3]> {
    ensure(
        [
            p.q,
            p.x,
            p.tables,
            p.row_table,
            p.positions,
            p.scores,
            p.status,
        ]
        .iter()
        .all(|&a| a != 0),
        "index score: null",
    )?;
    ensure(
        index_region(p.dim, p.group, p.block_size, p.layer, p.layers)
            && (1..=INDEX_HEADS_MAX).contains(&p.heads)
            && u64::from(p.q_stride) >= u64::from(p.heads) * u64::from(p.dim)
            && p.table_stride > 0
            && p.score_stride > 0
            && p.root.is_finite()
            && p.root > 0.0,
        "index score: geometry",
    )?;
    rows_grid(score_ctas(p.score_stride, p.rows), p.rows)
}

/// Rows from which the indexer's scores take their many-row form
/// ([`Qwen4Index::index_score_groups`]) where its key reads are aligned
/// ([`index_score_groups_grid`]). The 16-lane form stages the row's query in each of its
/// many blocks: on a B200 at 2,048 groups it takes 3.8 us at one row (the many-row form
/// 9.1) and 49 us at 64 (the many-row form 26).
pub const SCORE_GROUPS_ROWS: u32 = 16;

/// The many-row form's grid of the indexer's scores, refused unless each key is read
/// eight elements at a time from a 16-byte boundary.
pub fn index_score_groups_grid(p: &IndexScoreParams) -> Result<[u32; 3]> {
    index_score_grid(p)?;
    ensure(
        p.dim.is_multiple_of(8) && p.x.is_multiple_of(16),
        "index score groups: key alignment",
    )?;
    rows_grid(score_group_ctas(p.score_stride, p.rows), p.rows)
}

/// Whether the indexer's scores take their many-row form.
pub fn index_score_takes_groups(p: &IndexScoreParams) -> bool {
    p.rows >= SCORE_GROUPS_ROWS && index_score_groups_grid(p).is_ok()
}

/// Threads of the indexer's score block (`kScoreThreads`).
const SCORE_THREADS: u32 = 256;

/// Groups a score block holds at once (`kScoreGroups`): 16 lanes a group.
const SCORE_GROUPS: u32 = SCORE_THREADS / 16;

/// Blocks a row's scores take: as many as cover its widest row of groups
/// [`SCORE_GROUPS`] a block, but no more than about 1,024 over the launch (at least
/// four a row), each block taking the row's groups strided over the row's blocks. A
/// group's score does not depend on which block computes it.
fn score_ctas(score_stride: u32, rows: u32) -> u32 {
    score_stride
        .div_ceil(SCORE_GROUPS)
        .min(1024u32.div_ceil(rows.max(1)).max(4))
        .max(1)
}

/// Blocks a row's scores take in the many-row form: [`score_ctas`] at a group a thread.
fn score_group_ctas(score_stride: u32, rows: u32) -> u32 {
    score_stride
        .div_ceil(SCORE_THREADS)
        .min(1024u32.div_ceil(rows.max(1)).max(4))
        .max(1)
}

pub fn index_select_grid(p: &IndexSelectParams) -> Result<[u32; 3]> {
    ensure(
        p.scores != 0 && p.positions != 0 && p.groups != 0 && p.counts != 0 && p.status != 0,
        "index select: null",
    )?;
    ensure(
        p.group > 0
            && p.budget > 0
            && p.list_stride > p.budget
            && p.score_stride > 0
            && p.reserved == 0,
        "index select: geometry",
    )?;
    items_grid(u64::from(p.rows), 1, "index select: rows")
}

pub fn list_pages_grid(p: &ListPagesParams) -> Result<[u32; 3]> {
    ensure(
        [
            p.groups,
            p.counts,
            p.positions,
            p.tables,
            p.row_table,
            p.indptr,
            p.indices,
            p.status,
        ]
        .iter()
        .all(|&a| a != 0),
        "list pages: null",
    )?;
    ensure(
        (1..=INDEX_GROUP_MAX).contains(&p.group)
            && p.block_size > 0
            && p.layers > 0
            && p.list_stride > 0
            && p.table_stride > 0,
        "list pages: layout",
    )?;
    ensure(
        p.page_size > 0
            && p.group.is_multiple_of(p.page_size)
            && p.block_size.is_multiple_of(p.page_size)
            && p.key_off.is_multiple_of(p.page_size),
        "list pages: a page's keys consecutive in one block",
    )?;
    items_grid(u64::from(p.rows), 1, "list pages: rows")
}

pub fn attend_pages_grid(p: &AttendPagesParams) -> Result<[u32; 3]> {
    ensure(
        [
            p.q,
            p.o,
            p.k_base,
            p.v_base,
            p.indptr,
            p.indices,
            p.last_page_len,
            p.scores,
            p.status,
        ]
        .iter()
        .all(|&a| a != 0),
        "attend pages: null",
    )?;
    ensure(
        p.kv_heads > 0 && p.q_heads.is_multiple_of(p.kv_heads),
        "attend pages: whole query groups",
    )?;
    ensure(
        p.head_dim > 0 && p.head_dim <= ELEMENT_THREADS,
        "attend pages: head dim at most 256",
    )?;
    let width = u64::from(p.kv_heads) * u64::from(p.head_dim);
    ensure(
        p.page_size > 0
            && u64::from(p.k_page_stride) == u64::from(p.page_size) * width
            && p.v_page_stride == p.k_page_stride,
        "attend pages: pages of consecutive pool rows",
    )?;
    ensure(p.list_cap > 0 && p.reserved == 0, "attend pages: layout")?;
    ensure(p.scale.is_finite(), "attend pages: scale")?;
    rows_grid(p.q_heads, p.rows)
}

/// Whether a grid launches anything: a launch over no rows is none.
/// Activation rows the skinny GEMM takes at most (`q4s::kRows`), the weight rows of its
/// block (`kCols`), the K of a stage of its pipeline (`kStageK`) and its block.
pub const SKINNY_ROWS: u32 = 8;
const SKINNY_COLS: u32 = 16;
pub const SKINNY_STAGE_K: u32 = 64;
const SKINNY_THREADS: u32 = 32;

/// Threads of a narrow expert GEMM block (four epilogue warps, a producer and an MMA
/// warp), the weight rows of its tiles, and the most rows of one expert it takes.
const NARROW_THREADS: u32 = 192;
pub const NARROW_TILE_N: u32 = 128;
pub const NARROW_ROWS: u32 = 16;

/// The narrow expert GEMM's grid: `ctas` blocks, which take the launch's slots' 128-row
/// tiles of the weight in turn.
pub fn narrow_grid(p: &MoeNarrowParams) -> Result<[u32; 3]> {
    ensure(
        p.w_scales != 0 && p.a_scales != 0 && p.out != 0 && p.ends != 0 && p.status != 0,
        "narrow experts: null",
    )?;
    ensure(
        p.n > 0
            && p.n.is_multiple_of(NARROW_TILE_N)
            && p.k > 0
            && p.k.is_multiple_of(BLOCK)
            && p.k / BLOCK <= NARROW_K_BLOCKS_MAX
            && p.out_stride >= p.n
            && p.m_pad > 0
            && (1..=EXPERTS_MAX).contains(&p.experts),
        "narrow experts: shape",
    )?;
    ensure(
        (1..=p.experts).contains(&p.slots)
            && (1..=p.slots * (p.n / NARROW_TILE_N)).contains(&p.ctas),
        "narrow experts: slots",
    )?;
    Ok([p.ctas, 1, 1])
}

/// A block a 16 weight rows over one range of K: `(⌈n / 16⌉, splits)`. Refused unless
/// each range of K is whole stages, and a BF16 output is one range.
pub fn skinny_grid(p: &SkinnyParams) -> Result<[u32; 3]> {
    ensure(p.x != 0 && p.w != 0 && p.out != 0, "skinny: null")?;
    ensure(p.rows <= SKINNY_ROWS, "skinny: more rows than its tile")?;
    ensure(
        p.n > 0 && p.splits > 0 && p.splits <= MAX_GRID_Y && (p.out_f32 != 0 || p.splits == 1),
        "skinny: form",
    )?;
    ensure(
        p.k > 0 && p.k.is_multiple_of(p.splits * SKINNY_STAGE_K),
        "skinny: K in whole stages",
    )?;
    Ok([p.n.div_ceil(SKINNY_COLS), p.splits, 1])
}

/// [`skinny_grid`] of the router's logits, refused unless the GEMM writes BF16 rows of one
/// range of K that the router reads whole as its logits (its rows, its stride the GEMM's
/// width), [`route_grid`] accepts the router, and `done` is given.
pub fn skinny_route_grid(p: &SkinnyRouteParams) -> Result<[u32; 3]> {
    let (g, r) = (&p.gemm, &p.route);
    let grid = skinny_grid(g)?;
    route_grid(r)?;
    ensure(g.out_f32 == 0 && g.splits == 1, "skinny route: BF16 logits")?;
    ensure(
        r.logits == g.out && r.rows == g.rows && r.logits_stride == g.n,
        "skinny route: the router reads the GEMM's rows",
    )?;
    ensure(p.done != 0 && p.reserved == 0, "skinny route: done")?;
    Ok(grid)
}

/// Rows the mixer's fused up projection takes at most (`q4k::kMixerRows`), the most K
/// (rank) its stages hold (`q4s::kMixerStages`), its warps (each a tile of 16 weight
/// rows) and the threads of its block.
pub const MIXER_UP_ROWS: u32 = SKINNY_ROWS;
pub const MIXER_UP_RANK: u32 = 4 * SKINNY_STAGE_K;
const MIXER_UP_WARPS: u32 = 4;
/// The K of one `mma.sync`: the fused mixer's rank is whole blocks of it.
const MIXER_UP_K_BLOCK: u32 = 16;
const MIXER_UP_THREADS: u32 = MIXER_UP_WARPS * 32;

/// Four warps a block, each `E = 16 / S` elements of every one of the `S` streams:
/// `(⌈hidden / 4E⌉)`.
/// Refused unless `a` and `u` stay in the kernel, the rank is whole MMA blocks its stages
/// hold, and [`mix_act_grid`] and [`mix_out_grid`] would accept the activations and the
/// block input.
pub fn mixer_up_grid(p: &MixerUpParams) -> Result<[u32; 3]> {
    let (a, o) = (&p.act, &p.out);
    ensure(a.a == 0 && o.u == 0, "mixer up: a and u stay in the kernel")?;
    ensure(
        p.w != 0 && o.hn != 0 && o.x != 0 && (a.inject == 0 || a.beta != 0),
        "mixer up: null",
    )?;
    ensure(
        a.rows == o.rows && a.rows <= MIXER_UP_ROWS && a.streams == o.streams,
        "mixer up: rows and streams",
    )?;
    ensure(
        a.rank > 0 && a.rank.is_multiple_of(MIXER_UP_K_BLOCK) && a.rank <= MIXER_UP_RANK,
        "mixer up: rank",
    )?;
    let w = width(o.streams, o.hidden, "mixer up: widths")?;
    let cols = a
        .rank
        .checked_add(a.inject)
        .ok_or_else(|| refuse("mixer up: width"))?;
    if a.x != 0 {
        ensure(a.x_stride >= cols, "mixer up: stride")?;
    } else {
        ensure(
            a.parts != 0 && a.splits > 0 && a.part_rows >= a.rows,
            "mixer up: partial sums",
        )?;
    }
    ensure(
        a.beta_stride >= a.inject && a.reserved == 0 && o.hn_stride >= w && o.x_stride >= o.hidden,
        "mixer up: strides",
    )?;
    Ok([
        o.hidden
            .div_ceil(MIXER_UP_WARPS * (SKINNY_COLS / o.streams)),
        1,
        1,
    ])
}

fn empty(grid: [u32; 3], rows: u32) -> bool {
    rows == 0 || grid.contains(&0)
}

/// The `qwen4_ops` image on a device: the n-gram injection, the residual mixer and the
/// DeltaNet's small kernels; the `_fast` entries are their namesakes with the logistic
/// functions' f32 path ([`super::fn_probe`]), the fast profile's.
pub struct Qwen4Ops {
    _module: KernelModule,
    ngram_gather: Kernel,
    ngram_gate: Kernel,
    ngram_inject: Kernel,
    ngram_inject_fast: Kernel,
    mix_in: Kernel,
    mix_in_rows: Kernel,
    mix_in_vec: Kernel,
    mix_in_model: Kernel,
    mix_in_model_large: Kernel,
    mix_act: Kernel,
    mix_act_fast: Kernel,
    mix_act_reference: Kernel,
    mix_act_fast_reference: Kernel,
    mix_out: Kernel,
    mix_out_fast: Kernel,
    mix_out_reference: Kernel,
    mix_out_fast_reference: Kernel,
    dn_norm: Kernel,
    dn_norm_fast: Kernel,
    dn_widen: Kernel,
}

/// Binds `symbol` of `image`, refused unless its launch contract is a block of `threads`
/// taking a `P`.
pub(super) fn bound<P>(
    m: &KernelModule,
    image: &str,
    symbol: &str,
    threads: u32,
) -> Result<Kernel> {
    let k = m.bound_kernel(image, symbol)?;
    if k.meta().block != [threads, 1, 1]
        || k.meta().params_bytes as usize != std::mem::size_of::<P>()
    {
        return Err(CudaError::new(format!("{symbol}: launch contract")));
    }
    Ok(k)
}

impl Qwen4Ops {
    pub const IMAGE: &'static str = "qwen4_ops";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Ops> {
        Qwen4Ops::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Ops> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Ops {
            ngram_gather: bound::<NgramGatherParams>(
                &m,
                i,
                "eidola_qwen4_ngram_gather",
                ELEMENT_THREADS,
            )?,
            ngram_gate: bound::<NgramGateParams>(&m, i, "eidola_qwen4_ngram_gate", UNIT_THREADS)?,
            ngram_inject: bound::<NgramInjectParams>(
                &m,
                i,
                "eidola_qwen4_ngram_inject",
                ELEMENT_THREADS,
            )?,
            ngram_inject_fast: bound::<NgramInjectParams>(
                &m,
                i,
                "eidola_qwen4_ngram_inject_fast",
                ELEMENT_THREADS,
            )?,
            mix_in: bound::<MixInParams>(&m, i, "eidola_qwen4_mix_in", UNIT_THREADS)?,
            mix_in_rows: bound::<MixInParams>(&m, i, "eidola_qwen4_mix_in_rows", BLOCK_THREADS)?,
            mix_in_model_large: bound::<MixInParams>(
                &m,
                i,
                "eidola_qwen4_mix_in_model_large",
                BLOCK_THREADS,
            )?,
            mix_in_model: bound::<MixInParams>(&m, i, "eidola_qwen4_mix_in_model", VEC_THREADS)?,
            mix_in_vec: bound::<MixInParams>(&m, i, "eidola_qwen4_mix_in_vec", VEC_THREADS)?,
            mix_act: bound::<MixActParams>(&m, i, "eidola_qwen4_mix_act", ELEMENT_THREADS)?,
            mix_act_fast: bound::<MixActParams>(
                &m,
                i,
                "eidola_qwen4_mix_act_fast",
                ELEMENT_THREADS,
            )?,
            mix_act_reference: bound::<MixActParams>(
                &m,
                i,
                "eidola_qwen4_mix_act_reference",
                ELEMENT_THREADS,
            )?,
            mix_act_fast_reference: bound::<MixActParams>(
                &m,
                i,
                "eidola_qwen4_mix_act_fast_reference",
                ELEMENT_THREADS,
            )?,
            mix_out: bound::<MixOutParams>(&m, i, "eidola_qwen4_mix_out", ELEMENT_THREADS)?,
            mix_out_fast: bound::<MixOutParams>(
                &m,
                i,
                "eidola_qwen4_mix_out_fast",
                ELEMENT_THREADS,
            )?,
            mix_out_reference: bound::<MixOutParams>(
                &m,
                i,
                "eidola_qwen4_mix_out_reference",
                ELEMENT_THREADS,
            )?,
            mix_out_fast_reference: bound::<MixOutParams>(
                &m,
                i,
                "eidola_qwen4_mix_out_fast_reference",
                ELEMENT_THREADS,
            )?,
            dn_norm: bound::<DnNormParams>(&m, i, "eidola_qwen4_dn_norm", BLOCK_THREADS)?,
            dn_norm_fast: bound::<DnNormParams>(&m, i, "eidola_qwen4_dn_norm_fast", BLOCK_THREADS)?,
            dn_widen: bound::<DnWidenParams>(&m, i, "eidola_qwen4_dn_widen", BLOCK_THREADS)?,
            _module: m,
        })
    }
}

/// The `qwen4_moe` image on a device: the router, the experts' quantisers and exact GEMM,
/// the block output's sum into the residual streams, and the grouped expert GEMM's
/// per-group arrays, alone and in the launch of the experts' input quantiser.
pub struct Qwen4Moe {
    _module: KernelModule,
    route: Kernel,
    quant_gather: Kernel,
    permute_gather: Kernel,
    swiglu_quant: Kernel,
    swiglu_quant_fast: Kernel,
    lin8_expert: Kernel,
    moe_finalize: Kernel,
    moe_finalize_rows: Kernel,
    moe_finalize_vec: Kernel,
    moe_finalize_model: Kernel,
    moe_finalize_model_large: Kernel,
    moe_groups: Kernel,
    quant_gather_groups: Kernel,
}

impl Qwen4Moe {
    pub const IMAGE: &'static str = "qwen4_moe";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Moe> {
        Qwen4Moe::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Moe> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Moe {
            route: bound::<RouteParams>(&m, i, "eidola_qwen4_route", ROUTE_THREADS)?,
            permute_gather: bound::<PermuteGatherParams>(
                &m,
                i,
                "eidola_qwen4_permute_gather",
                BLOCK_THREADS,
            )?,
            quant_gather: bound::<QuantGatherParams>(
                &m,
                i,
                "eidola_qwen4_quant_gather",
                BLOCK_THREADS,
            )?,
            swiglu_quant: bound::<SwigluQuantParams>(
                &m,
                i,
                "eidola_qwen4_swiglu_quant",
                BLOCK_THREADS,
            )?,
            swiglu_quant_fast: bound::<SwigluQuantParams>(
                &m,
                i,
                "eidola_qwen4_swiglu_quant_fast",
                BLOCK_THREADS,
            )?,
            lin8_expert: bound::<Lin8ExpertParams>(
                &m,
                i,
                "eidola_qwen4_lin8_expert",
                BLOCK_THREADS,
            )?,
            moe_finalize: {
                let k = bound::<MoeFinalizeParams>(
                    &m,
                    i,
                    "eidola_qwen4_moe_finalize",
                    FINALIZE_THREADS,
                )?;
                if k.meta().cluster != [FINALIZE_CLUSTER, 1, 1] {
                    return Err(refuse("moe finalize: cluster"));
                }
                k
            },
            moe_finalize_rows: bound::<MoeFinalizeParams>(
                &m,
                i,
                "eidola_qwen4_moe_finalize_rows",
                FINALIZE_ROWS_THREADS,
            )?,
            moe_finalize_model_large: bound::<MoeFinalizeParams>(
                &m,
                i,
                "eidola_qwen4_moe_finalize_model_large",
                BLOCK_THREADS,
            )?,
            moe_finalize_model: bound::<MoeFinalizeParams>(
                &m,
                i,
                "eidola_qwen4_moe_finalize_model",
                VEC_THREADS,
            )?,
            moe_finalize_vec: bound::<MoeFinalizeParams>(
                &m,
                i,
                "eidola_qwen4_moe_finalize_vec",
                VEC_THREADS,
            )?,
            moe_groups: bound::<MoeGroupsParams>(&m, i, "eidola_qwen4_moe_groups", BLOCK_THREADS)?,
            quant_gather_groups: bound::<GatherGroupsParams>(
                &m,
                i,
                "eidola_qwen4_quant_gather_groups",
                BLOCK_THREADS,
            )?,
            _module: m,
        })
    }
}

/// The `qwen4_index` image on a device: the sparse-attention indexer's keys, scores and
/// selection, and the pages of the keys a selection names, for FA2 and for the exact
/// attention over them in place.
pub struct Qwen4Index {
    _module: KernelModule,
    index_raw: Kernel,
    index_compress: Kernel,
    index_score: Kernel,
    index_score_mispaired: Kernel,
    index_score_groups: Kernel,
    index_select: Kernel,
    list_pages: Kernel,
    attend_pages: Kernel,
}

impl Qwen4Index {
    pub const IMAGE: &'static str = "qwen4_index";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Index> {
        Qwen4Index::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Index> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Index {
            index_raw: bound::<IndexKeyParams>(&m, i, "eidola_qwen4_index_raw", BLOCK_THREADS)?,
            index_compress: bound::<IndexKeyParams>(
                &m,
                i,
                "eidola_qwen4_index_compress",
                BLOCK_THREADS,
            )?,
            index_score: bound::<IndexScoreParams>(
                &m,
                i,
                "eidola_qwen4_index_score",
                SCORE_THREADS,
            )?,
            index_score_mispaired: bound::<IndexScoreParams>(
                &m,
                i,
                "eidola_qwen4_index_score_mispaired",
                SCORE_THREADS,
            )?,
            index_score_groups: bound::<IndexScoreParams>(
                &m,
                i,
                "eidola_qwen4_index_score_groups",
                SCORE_THREADS,
            )?,
            index_select: bound::<IndexSelectParams>(
                &m,
                i,
                "eidola_qwen4_index_select",
                SELECT_THREADS,
            )?,
            list_pages: bound::<ListPagesParams>(&m, i, "eidola_qwen4_list_pages", BLOCK_THREADS)?,
            attend_pages: bound::<AttendPagesParams>(
                &m,
                i,
                "eidola_qwen4_attend_pages",
                ELEMENT_THREADS,
            )?,
            _module: m,
        })
    }
}

/// The `qwen4_skinny` image on a device: the BF16 projections of up to 8 rows on
/// `mma.sync`, the same kernel over a reordered K that only the device test launches, and
/// the mixer's up projection with its activations and block input.
pub struct Qwen4Skinny {
    _module: KernelModule,
    skinny: Kernel,
    skinny_reordered: Kernel,
    mixer: Kernel,
    route: Kernel,
}

impl Qwen4Skinny {
    pub const IMAGE: &'static str = "qwen4_skinny";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Skinny> {
        Qwen4Skinny::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Skinny> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Skinny {
            skinny: bound::<SkinnyParams>(&m, i, "eidola_qwen4_skinny", SKINNY_THREADS)?,
            skinny_reordered: bound::<SkinnyParams>(
                &m,
                i,
                "eidola_qwen4_skinny_reordered",
                SKINNY_THREADS,
            )?,
            mixer: bound::<MixerUpParams>(&m, i, "eidola_qwen4_skinny_mixer", MIXER_UP_THREADS)?,
            route: bound::<SkinnyRouteParams>(&m, i, "eidola_qwen4_skinny_route", SKINNY_THREADS)?,
            _module: m,
        })
    }
}

/// Launches a Qwen4 entry over `grid` with its parameter struct by value, as a
/// programmatic dependent launch: its blocks may start while the kernel before it on the
/// stream finishes, the entry waiting on that grid before it reads anything
/// (`csrc/qwen4_pdl.cuh`).
///
/// # Safety
///
/// `kernel` takes a `P` by value; every array `p` names holds what the kernel reads and
/// writes until the launch completes.
pub(super) unsafe fn launch_q4<P: Copy>(
    gpu: &Gpu,
    kernel: &Kernel,
    grid: [u32; 3],
    p: &P,
) -> Result<()> {
    let mut value = *p;
    let mut args = [(&raw mut value).cast::<std::ffi::c_void>()];
    // SAFETY: the caller's.
    unsafe { kernel.launch_dependent(gpu.stream(), grid, &mut args) }
}

macro_rules! launcher {
    ($(#[$doc:meta])* $name:ident, $kernel:ident, $params:ty, $grid:ident, $rows:expr) => {
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// Every array the struct names must be a live device allocation of this context
        /// holding what `csrc/qwen4_abi.cuh` documents for the counts given, until the
        /// launch completes, and every index the struct's arrays hold must be in range.
        pub unsafe fn $name(&self, gpu: &Gpu, p: &$params) -> Result<()> {
            let grid = $grid(p)?;
            let rows: fn(&$params) -> u32 = $rows;
            if empty(grid, rows(p)) {
                return Ok(());
            }
            // SAFETY: the kernel takes `$params` by value, checked by its grid function;
            // every Qwen4 entry waits on the grids before it (`csrc/qwen4_pdl.cuh`).
            unsafe { launch_q4(gpu, &self.$kernel, grid, p) }
        }
    };
}

impl Qwen4Ops {
    launcher!(
        /// The hashed n-gram embedding of rows `0 .. p.rows`.
        ngram_gather, ngram_gather, NgramGatherParams, ngram_gather_grid, |p| p.rows);
    launcher!(
        /// The n-gram injection's gate: `G` and `N` of rows `0 .. p.rows`.
        ngram_gate, ngram_gate, NgramGateParams, ngram_gate_grid, |p| p.rows);
    launcher!(
        /// The n-gram injection's convolution and add, after [`Qwen4Ops::ngram_gate`].
        ngram_inject, ngram_inject, NgramInjectParams, ngram_inject_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Ops::ngram_inject`] with the f32 path.
        ngram_inject_fast, ngram_inject_fast, NgramInjectParams, ngram_inject_grid, |p| p.rows);
    launcher!(
        /// The residual combine and the streams' norm, a block a (row, stream).
        mix_in_block, mix_in, MixInParams, mix_in_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Ops::mix_in_block`]'s bits, a half-warp a (row, stream).
        mix_in_rows, mix_in_rows, MixInParams, mix_in_rows_grid, |p| p.rows);
    /// [`Qwen4Ops::mix_in_block`]'s bits, with shared norm factors and rows sized
    /// for four streams of 2048. Batches above 1024 use 128 threads per block;
    /// other geometries use the general vector form.
    ///
    /// # Safety
    ///
    /// [`Qwen4Ops::mix_in_block`]'s allocation contract.
    pub unsafe fn mix_in_vec(&self, gpu: &Gpu, p: &MixInParams) -> Result<()> {
        let grid = mix_in_vec_grid(p)?;
        if p.rows == 0 {
            return Ok(());
        }
        let kernel = if p.hidden == 2048 && p.streams == 4 {
            if p.rows > 1024 {
                &self.mix_in_model_large
            } else {
                &self.mix_in_model
            }
        } else {
            &self.mix_in_vec
        };
        // SAFETY: the grid validates the arrays; the model entry's widths match.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }

    /// The residual combine and norm. Small four-split model rows use a block per
    /// stream to overlap their input loads; larger passes share each row's output.
    ///
    /// # Safety
    ///
    /// [`Qwen4Ops::mix_in_block`]'s.
    pub unsafe fn mix_in(&self, gpu: &Gpu, p: &MixInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe {
            if p.rows <= 32
                && p.hidden == 2048
                && p.streams == 4
                && p.source == MIX_PARTS
                && p.splits == 4
            {
                self.mix_in_block(gpu, p)
            } else {
                self.mix_in_vec(gpu, p)
            }
        }
    }
    /// The mixer's bottleneck activations and stream weights. Larger batches
    /// share blocks across row boundaries to fill the short stream-weight tail.
    ///
    /// # Safety
    /// The parameter arrays and strides satisfy [`mix_act_grid`] and stay live
    /// until the launch completes.
    pub unsafe fn mix_act(&self, gpu: &Gpu, p: &MixActParams) -> Result<()> {
        // SAFETY: the caller's allocation contract.
        unsafe { self.mix_act_selected(gpu, p, false) }
    }

    /// [`Self::mix_act`] with the f32 logistic path.
    ///
    /// # Safety
    /// The same allocation contract as [`Self::mix_act`].
    pub unsafe fn mix_act_fast(&self, gpu: &Gpu, p: &MixActParams) -> Result<()> {
        // SAFETY: the caller's allocation contract.
        unsafe { self.mix_act_selected(gpu, p, true) }
    }

    unsafe fn mix_act_selected(&self, gpu: &Gpu, p: &MixActParams, fast: bool) -> Result<()> {
        let grid = mix_act_grid(p)?;
        if p.rows == 0 {
            return Ok(());
        }
        let kernel = match (p.rows <= 128, fast) {
            (true, false) => &self.mix_act_reference,
            (true, true) => &self.mix_act_fast_reference,
            (false, false) => &self.mix_act,
            (false, true) => &self.mix_act_fast,
        };
        // SAFETY: the selected entry and grid have the same element ownership.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }
    /// The mixer's block input; four values a thread for batches above 128 rows.
    ///
    /// # Safety
    /// The parameter arrays and strides satisfy [`mix_out_grid`] and stay live
    /// until the launch completes.
    pub unsafe fn mix_out(&self, gpu: &Gpu, p: &MixOutParams) -> Result<()> {
        // SAFETY: the caller's allocation contract.
        unsafe { self.mix_out_selected(gpu, p, false) }
    }

    /// [`Self::mix_out`] with the f32 logistic path.
    ///
    /// # Safety
    /// The same allocation contract as [`Self::mix_out`].
    pub unsafe fn mix_out_fast(&self, gpu: &Gpu, p: &MixOutParams) -> Result<()> {
        // SAFETY: the caller's allocation contract.
        unsafe { self.mix_out_selected(gpu, p, true) }
    }

    unsafe fn mix_out_selected(&self, gpu: &Gpu, p: &MixOutParams, fast: bool) -> Result<()> {
        let grid = mix_out_grid(p)?;
        if p.rows == 0 {
            return Ok(());
        }
        let kernel = match (p.rows <= 128 || p.streams != 4, fast) {
            (true, false) => &self.mix_out_reference,
            (true, true) => &self.mix_out_fast_reference,
            (false, false) => &self.mix_out,
            (false, true) => &self.mix_out_fast,
        };
        // SAFETY: the selected entry and grid have the same element ownership.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }
    launcher!(
        /// The DeltaNet's sigmoid-gated norm.
        dn_norm, dn_norm, DnNormParams, dn_norm_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Ops::dn_norm`] with the f32 path.
        dn_norm_fast, dn_norm_fast, DnNormParams, dn_norm_grid, |p| p.rows);
    launcher!(
        /// The DeltaNet's gate parameters widened to f32.
        dn_widen, dn_widen, DnWidenParams, dn_widen_grid, |p| p.heads);
}

impl Qwen4Moe {
    launcher!(
        /// The router over rows `0 .. p.rows`.
        route, route, RouteParams, route_grid, |p| p.rows);
    launcher!(
        /// The experts' input quantised into its pairs' rows.
        quant_gather, quant_gather, QuantGatherParams, quant_gather_grid, |p| p.rows);
    launcher!(
        /// Stable expert placement and input quantisation of at most 128 pairs; over no
        /// pairs it still launches, so the experts' ends are zeroed as the host's are.
        permute_gather, permute_gather, PermuteGatherParams, permute_gather_grid, |_| 1);
    launcher!(
        /// The experts' SwiGLU, quantised.
        swiglu_quant, swiglu_quant, SwigluQuantParams, swiglu_quant_grid, |p| p.pairs);
    launcher!(
        /// [`Qwen4Moe::swiglu_quant`] with the f32 path.
        swiglu_quant_fast, swiglu_quant_fast, SwigluQuantParams, swiglu_quant_grid, |p| p.pairs);
    launcher!(
        /// The exact profile's expert GEMM over the pairs.
        lin8_expert, lin8_expert, Lin8ExpertParams, lin8_expert_grid, |p| p.pairs);
    launcher!(
        /// The block output summed into the residual streams, and their next norm.
        moe_finalize_block, moe_finalize, MoeFinalizeParams, moe_finalize_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Moe::moe_finalize_block`]'s bits, a block of 128 a row.
        moe_finalize_rows, moe_finalize_rows, MoeFinalizeParams, moe_finalize_rows_grid,
        |p| p.rows);
    /// [`Qwen4Moe::moe_finalize_block`]'s bits, with shared norm factors and rows
    /// sized for the released top-eight, four-stream geometry. Batches above
    /// 1024 use 128 threads per block.
    ///
    /// # Safety
    ///
    /// [`Qwen4Moe::moe_finalize_block`]'s allocation and index contract.
    pub unsafe fn moe_finalize_vec(&self, gpu: &Gpu, p: &MoeFinalizeParams) -> Result<()> {
        let grid = moe_finalize_vec_grid(p)?;
        if p.rows == 0 {
            return Ok(());
        }
        let kernel = if p.hidden == 2048 && p.streams == 4 && p.top_k == 8 {
            if p.rows > 1024 {
                &self.moe_finalize_model_large
            } else {
                &self.moe_finalize_model
            }
        } else {
            &self.moe_finalize_vec
        };
        // SAFETY: the grid validates the arrays; the model entry's widths match.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }

    /// The MoE finalize in the executor's form: the vector form at every row count.
    ///
    /// # Safety
    ///
    /// [`Qwen4Moe::moe_finalize_block`]'s.
    pub unsafe fn moe_finalize(&self, gpu: &Gpu, p: &MoeFinalizeParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.moe_finalize_vec(gpu, p) }
    }
    launcher!(
        /// The grouped expert GEMM's per-group arrays from the permutation's layout.
        moe_groups, moe_groups, MoeGroupsParams, moe_groups_grid, |p| p.experts);
    launcher!(
        /// [`Qwen4Moe::quant_gather`] and [`Qwen4Moe::moe_groups`] in one launch.
        quant_gather_groups, quant_gather_groups, GatherGroupsParams, quant_gather_groups_grid,
        |p| p.groups.experts);
}

/// Threads of a block of the DeltaNet recurrence (`qwk::kDnThreads`).
const DN_REC_THREADS: u32 = 128;

/// The fast profile's DeltaNet recurrence (`qwen4_dn_rec`): the recurrence Qwen4 shares
/// with Qwen3.8 (`crate::deltanet`), in its grid and both its forms, with each product
/// fused into the sum it joins; and its entry over each lane's terms in reverse, for the
/// device test.
pub struct Qwen4DnRec {
    _module: KernelModule,
    rec: Kernel,
    rec_short: Kernel,
    rec_columns: Kernel,
    rec_reversed: Kernel,
}

impl Qwen4DnRec {
    pub const IMAGE: &'static str = "qwen4_dn_rec";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4DnRec> {
        Qwen4DnRec::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4DnRec> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        let entry = |symbol| bound::<DnRecParams>(&m, i, symbol, DN_REC_THREADS);
        Ok(Qwen4DnRec {
            rec: entry("eidola_qwen4_dn_rec")?,
            rec_short: entry("eidola_qwen4_dn_rec_short")?,
            rec_columns: bound::<DnRecParams>(&m, i, "eidola_qwen4_dn_rec_columns", 32)?,
            rec_reversed: entry("eidola_qwen4_dn_rec_reversed")?,
            _module: m,
        })
    }
}

impl Qwen4DnRec {
    launcher!(
        /// The fast recurrence over each of `p.seqs`' runs, staging its next positions by
        /// asynchronous copies while it runs these.
        rec, rec, DnRecParams, dn_rec_grid, |p| p.seq_count);
    /// The fast recurrence with columns kept in registers across positions.
    ///
    /// # Safety
    /// Every array and state image named by `p` must be a live allocation of this
    /// context with the layout and size documented by `csrc/qwen_abi.cuh`, until
    /// the launch completes. Every descriptor's positions and writes must be in range.
    pub unsafe fn rec_short(&self, gpu: &Gpu, p: &DnRecParams) -> Result<()> {
        let grid = dn_rec_grid(p)?;
        if empty(grid, p.seq_count) {
            return Ok(());
        }
        let kernel = if p.seq_count >= 32 && p.q.is_multiple_of(16) && p.k.is_multiple_of(16) {
            &self.rec_columns
        } else {
            &self.rec_short
        };
        // SAFETY: the caller owns all arrays described by the validated parameters.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }
    launcher!(
        /// [`Qwen4DnRec::rec`] with each lane's terms fused in descending order: not the
        /// recurrence's arithmetic, for the device test alone.
        rec_reversed, rec_reversed, DnRecParams, dn_rec_grid, |p| p.seq_count);
}

/// A DeltaNet step's copy group: its arrays when it has items, its buffer indices in
/// range, its rows `width` words wide.
fn dn_rows_ok(c: &DnRows, width: u32, what: &str) -> Result<()> {
    /// The copy groups' buffer count as the kernels' 32-bit word.
    const BUFFERS: u32 = 8;
    const _: () = assert!(BUFFERS as usize == crate::qwen::abi::COPY_BUFFERS);
    let buffers = BUFFERS;
    let g = &c.g;
    ensure(
        g.items == 0
            || [g.src_buf, g.src_row, g.dst_buf, g.dst_row]
                .iter()
                .all(|&a| a != 0),
        what,
    )?;
    ensure(g.width == width && c.staged < buffers, what)?;
    ensure(
        c.half == buffers || (c.half < buffers && c.half != c.staged && c.stride >= width),
        what,
    )?;
    ensure(c.reserved == 0, what)
}

/// `eidola_qwen4_dn_in`'s grid: a block a (position, key head), then a block an item of
/// `conv` and of `ab`.
pub fn dn_in_grid(p: &DnInParams) -> Result<[u32; 3]> {
    let q = &p.prep;
    ensure(
        [
            q.window,
            q.conv_w,
            q.exp_a_log,
            q.dt_bias,
            q.q,
            q.k,
            q.v,
            q.beta,
            q.alpha,
            p.status,
        ]
        .iter()
        .all(|&a| a != 0)
            && q.conv_in == 0
            && q.ab == 0,
        "dn in: arrays",
    )?;
    ensure(q.k_dim == crate::deltanet::KEY_DIM, "dn in: key dim 128")?;
    ensure(
        q.k_heads > 0 && q.v_heads.is_multiple_of(q.k_heads) && q.v_dim > 0,
        "dn in: heads",
    )?;
    ensure(q.reserved == 0, "dn in: reserved")?;
    let cd = 2 * q.k_heads * q.k_dim + q.v_heads * q.v_dim;
    dn_rows_ok(&p.conv, cd, "dn in: convolution rows")?;
    dn_rows_ok(&p.ab, 2 * q.v_heads, "dn in: gate rows")?;
    let blocks = u64::from(q.positions) * u64::from(q.k_heads)
        + u64::from(p.conv.g.items)
        + u64::from(p.ab.g.items);
    let x = u32::try_from(blocks)
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse("dn in: blocks"))?;
    Ok([x, 1, 1])
}

/// Key heads a block of the DeltaNet's vector form before its recurrence prepares
/// (`kDnVecKeyHeads`), and value heads a norm block of its form after normalises
/// (`kDnVecNormHeads`).
pub const DN_VEC_KEY_HEADS: u32 = 4;
pub const DN_VEC_NORM_HEADS: u32 = 8;

/// The general and retained input grid: a block a (position, [`DN_VEC_KEY_HEADS`] key heads),
/// then a block an item of `conv` and of `ab`, each of [`VEC_THREADS`].
/// The production wrapper selects a coalesced grid for the released geometry.
pub fn dn_in_vec_grid(p: &DnInParams) -> Result<[u32; 3]> {
    dn_in_grid(p)?;
    let q = &p.prep;
    let blocks = u64::from(q.positions) * u64::from(q.k_heads.div_ceil(DN_VEC_KEY_HEADS))
        + u64::from(p.conv.g.items)
        + u64::from(p.ab.g.items);
    let x = u32::try_from(blocks)
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse("dn in: blocks"))?;
    Ok([x, 1, 1])
}

/// `eidola_qwen4_dn_out_vec`'s grid: a block an item of `copy`'s groups, then a block an
/// (output row, [`DN_VEC_NORM_HEADS`] value heads), each of [`VEC_THREADS`].
pub fn dn_out_vec_grid(p: &DnOutParams) -> Result<[u32; 3]> {
    dn_out_grid(p)?;
    let c = &p.copy;
    let mut blocks: u64 = c.group[..c.groups as usize]
        .iter()
        .map(|g| u64::from(g.items))
        .sum();
    blocks += u64::from(p.norm.rows) * u64::from(p.norm.v_heads.div_ceil(DN_VEC_NORM_HEADS));
    let x = u32::try_from(blocks)
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse("dn out: blocks"))?;
    Ok([x, 1, 1])
}

/// `eidola_qwen4_dn_out`'s grid: a block an item of `copy`'s groups, then the gated
/// norm's blocks (none at no rows).
pub fn dn_out_grid(p: &DnOutParams) -> Result<[u32; 3]> {
    let c = &p.copy;
    ensure(
        c.groups as usize <= crate::qwen::abi::COPY_GROUPS && c.status != 0,
        "dn out: copies",
    )?;
    let mut blocks = 0u64;
    for g in &c.group[..c.groups as usize] {
        ensure(
            g.items == 0
                || [g.src_buf, g.src_row, g.dst_buf, g.dst_row]
                    .iter()
                    .all(|&a| a != 0),
            "dn out: copy arrays",
        )?;
        blocks += u64::from(g.items);
    }
    if p.norm.rows > 0 {
        let [x, _, _] = dn_norm_grid(&p.norm)?;
        ensure(p.o_rows != 0 && p.o_count > 0, "dn out: output rows")?;
        blocks += u64::from(x);
    }
    let x = u32::try_from(blocks)
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse("dn out: blocks"))?;
    Ok([x, 1, 1])
}

/// The DeltaNet's step around its recurrence (`qwen4_dn`): the staging and per-position
/// work before it, and the copies and gated norm after it.
pub struct Qwen4Dn {
    _module: KernelModule,
    dn_in: Kernel,
    dn_in_fast: Kernel,
    dn_out: Kernel,
    dn_out_fast: Kernel,
    dn_in_vec: Kernel,
    dn_in_vec_fast: Kernel,
    dn_in_vec_wide: Kernel,
    dn_in_vec_wide_fast: Kernel,
    dn_in_vec_reference: Kernel,
    dn_in_vec_fast_reference: Kernel,
    dn_out_vec: Kernel,
    dn_out_vec_fast: Kernel,
    dn_out_model: Kernel,
    dn_out_model_fast: Kernel,
    dn_out_wide: Kernel,
    dn_out_wide_fast: Kernel,
}

impl Qwen4Dn {
    pub const IMAGE: &'static str = "qwen4_dn";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Dn> {
        Qwen4Dn::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Dn> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Dn {
            dn_in: bound::<DnInParams>(&m, i, "eidola_qwen4_dn_in", BLOCK_THREADS)?,
            dn_in_fast: bound::<DnInParams>(&m, i, "eidola_qwen4_dn_in_fast", BLOCK_THREADS)?,
            dn_out: bound::<DnOutParams>(&m, i, "eidola_qwen4_dn_out", BLOCK_THREADS)?,
            dn_out_fast: bound::<DnOutParams>(&m, i, "eidola_qwen4_dn_out_fast", BLOCK_THREADS)?,
            dn_in_vec: bound::<DnInParams>(&m, i, "eidola_qwen4_dn_in_vec", VEC_THREADS)?,
            dn_in_vec_fast: bound::<DnInParams>(&m, i, "eidola_qwen4_dn_in_vec_fast", VEC_THREADS)?,
            dn_in_vec_wide: bound::<DnInParams>(&m, i, "eidola_qwen4_dn_in_vec_wide", VEC_THREADS)?,
            dn_in_vec_wide_fast: bound::<DnInParams>(
                &m,
                i,
                "eidola_qwen4_dn_in_vec_wide_fast",
                VEC_THREADS,
            )?,
            dn_in_vec_reference: bound::<DnInParams>(
                &m,
                i,
                "eidola_qwen4_dn_in_vec_reference",
                VEC_THREADS,
            )?,
            dn_in_vec_fast_reference: bound::<DnInParams>(
                &m,
                i,
                "eidola_qwen4_dn_in_vec_fast_reference",
                VEC_THREADS,
            )?,
            dn_out_vec: bound::<DnOutParams>(&m, i, "eidola_qwen4_dn_out_vec", VEC_THREADS)?,
            dn_out_vec_fast: bound::<DnOutParams>(
                &m,
                i,
                "eidola_qwen4_dn_out_vec_fast",
                VEC_THREADS,
            )?,
            dn_out_model: bound::<DnOutParams>(&m, i, "eidola_qwen4_dn_out_model", VEC_THREADS)?,
            dn_out_model_fast: bound::<DnOutParams>(
                &m,
                i,
                "eidola_qwen4_dn_out_model_fast",
                VEC_THREADS,
            )?,
            dn_out_wide: bound::<DnOutParams>(&m, i, "eidola_qwen4_dn_out_wide", VEC_THREADS)?,
            dn_out_wide_fast: bound::<DnOutParams>(
                &m,
                i,
                "eidola_qwen4_dn_out_wide_fast",
                VEC_THREADS,
            )?,
            _module: m,
        })
    }
}

impl Qwen4Dn {
    launcher!(
        /// The staged rows and per-position values before the recurrence, a block a
        /// (position, key head).
        dn_in_heads, dn_in, DnInParams, dn_in_grid, |_| 1);
    launcher!(
        /// [`Qwen4Dn::dn_in_heads`] with the f32 path.
        dn_in_heads_fast, dn_in_fast, DnInParams, dn_in_grid, |_| 1);
    launcher!(
        /// The copies and gated norm after the recurrence, a warp a (row, head).
        dn_out_warps, dn_out, DnOutParams, dn_out_grid, |_| 1);
    launcher!(
        /// [`Qwen4Dn::dn_out_warps`] with the f32 path.
        dn_out_warps_fast, dn_out_fast, DnOutParams, dn_out_grid, |_| 1);
    /// The staged input's bits with coalesced channels for 128-wide grouped heads,
    /// and the general vector form for other geometries.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_in_heads`]'s allocation and index contract.
    pub unsafe fn dn_in_vec(&self, gpu: &Gpu, p: &DnInParams) -> Result<()> {
        // SAFETY: the caller's allocation and index contract.
        unsafe { self.dn_in_selected(gpu, p, false) }
    }

    /// [`Qwen4Dn::dn_in_vec`] with the f32 logistic path.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_in_heads`]'s allocation and index contract.
    pub unsafe fn dn_in_vec_fast(&self, gpu: &Gpu, p: &DnInParams) -> Result<()> {
        // SAFETY: the caller's allocation and index contract.
        unsafe { self.dn_in_selected(gpu, p, true) }
    }

    unsafe fn dn_in_selected(&self, gpu: &Gpu, p: &DnInParams, fast: bool) -> Result<()> {
        let mut grid = dn_in_vec_grid(p)?;
        let q = &p.prep;
        let coalesced = q.k_dim == 128
            && q.v_dim == 128
            && q.v_heads == 32
            && q.k_heads == 16
            && q.conv_w.is_multiple_of(16);
        let wide = q.positions >= 128;
        if coalesced {
            grid[0] = q.positions * (if wide { 2 } else { 4 })
                + p.conv.g.items
                + q.positions.max(p.ab.g.items).div_ceil(8);
        }
        if empty(grid, 1) {
            return Ok(());
        }
        let kernel = match (coalesced, fast) {
            (true, false) if wide => &self.dn_in_vec_wide,
            (true, true) if wide => &self.dn_in_vec_wide_fast,
            (true, false) => &self.dn_in_vec,
            (true, true) => &self.dn_in_vec_fast,
            (false, false) => &self.dn_in_vec_reference,
            (false, true) => &self.dn_in_vec_fast_reference,
        };
        // SAFETY: the common grid validates the arrays; the selected geometry
        // satisfies the coalesced entry's constant head widths and alignment.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }

    /// The gated norm's bits, with padded shared rows for the released geometry.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_out_warps`]'s allocation and index contract.
    pub unsafe fn dn_out_vec(&self, gpu: &Gpu, p: &DnOutParams) -> Result<()> {
        // SAFETY: the caller's allocation and index contract.
        unsafe { self.dn_out_selected(gpu, p, false) }
    }

    /// [`Qwen4Dn::dn_out_vec`] with the f32 logistic path.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_out_warps`]'s allocation and index contract.
    pub unsafe fn dn_out_vec_fast(&self, gpu: &Gpu, p: &DnOutParams) -> Result<()> {
        // SAFETY: the caller's allocation and index contract.
        unsafe { self.dn_out_selected(gpu, p, true) }
    }

    unsafe fn dn_out_selected(&self, gpu: &Gpu, p: &DnOutParams, fast: bool) -> Result<()> {
        let mut grid = dn_out_vec_grid(p)?;
        let model = p.norm.v_heads == 32 && p.norm.v_dim == 128;
        let wide = p.norm.rows > 512;
        if model && wide {
            grid[0] -= p.norm.rows * 2;
        }
        if empty(grid, 1) {
            return Ok(());
        }
        let kernel = match (model, fast) {
            (true, false) if wide => &self.dn_out_wide,
            (true, true) if wide => &self.dn_out_wide_fast,
            (true, false) => &self.dn_out_model,
            (true, true) => &self.dn_out_model_fast,
            (false, false) => &self.dn_out_vec,
            (false, true) => &self.dn_out_vec_fast,
        };
        // SAFETY: the common grid validates the arrays; the selected geometry
        // satisfies the fixed-width entry's head count and width.
        unsafe { launch_q4(gpu, kernel, grid, p) }
    }

    /// The staged rows and per-position values before the recurrence in the executor's
    /// form: the vector form.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_in_heads`]'.
    pub unsafe fn dn_in(&self, gpu: &Gpu, p: &DnInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.dn_in_vec(gpu, p) }
    }

    /// [`Qwen4Dn::dn_in`] with the f32 path.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_in_heads`]'.
    pub unsafe fn dn_in_fast(&self, gpu: &Gpu, p: &DnInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.dn_in_vec_fast(gpu, p) }
    }

    /// The copies and gated norm after the recurrence in the executor's form: the vector
    /// form.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_out_warps`]'.
    pub unsafe fn dn_out(&self, gpu: &Gpu, p: &DnOutParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.dn_out_vec(gpu, p) }
    }

    /// [`Qwen4Dn::dn_out`] with the f32 path.
    ///
    /// # Safety
    ///
    /// [`Qwen4Dn::dn_out_warps`]'.
    pub unsafe fn dn_out_fast(&self, gpu: &Gpu, p: &DnOutParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.dn_out_vec_fast(gpu, p) }
    }
}

/// Qwen4's expert GEMM at up to [`NARROW_ROWS`] rows an expert (`qwen4_moe_narrow`), its
/// two entries of another arithmetic, and its entry of a poisoned placement hint, for the
/// device test.
pub struct Qwen4Narrow {
    _module: KernelModule,
    narrow: Kernel,
    narrow_unfused: Kernel,
    narrow_reversed: Kernel,
    narrow_poisoned_hint: Kernel,
}

impl Qwen4Narrow {
    pub const IMAGE: &'static str = "qwen4_moe_narrow";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Narrow> {
        Qwen4Narrow::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Narrow> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        let entry = |symbol| bound::<MoeNarrowParams>(&m, i, symbol, NARROW_THREADS);
        Ok(Qwen4Narrow {
            narrow: entry("eidola_qwen4_moe_narrow")?,
            narrow_unfused: entry("eidola_qwen4_moe_narrow_unfused")?,
            narrow_reversed: entry("eidola_qwen4_moe_narrow_reversed")?,
            narrow_poisoned_hint: entry("eidola_qwen4_moe_narrow_poisoned_hint")?,
            _module: m,
        })
    }
}

impl Qwen4Narrow {
    launcher!(
        /// Each routed expert's rows of `p.a_map` through its weight into `p.out`.
        narrow, narrow, MoeNarrowParams, narrow_grid, |p| p.slots);
    launcher!(
        /// [`Qwen4Narrow::narrow`] promoting by `acc + d · s` rounded twice: not the
        /// product's arithmetic, for the device test alone.
        narrow_unfused, narrow_unfused, MoeNarrowParams, narrow_grid, |p| p.slots);
    launcher!(
        /// [`Qwen4Narrow::narrow`] over the blocks of K last first: not the product's
        /// order, for the device test alone.
        narrow_reversed, narrow_reversed, MoeNarrowParams, narrow_grid, |p| p.slots);
    launcher!(
        /// [`Qwen4Narrow::narrow`] with the placement it reads before its wait, for the
        /// prefetch alone, huge and negative values: the product's bits, for the device
        /// test alone.
        narrow_poisoned_hint, narrow_poisoned_hint, MoeNarrowParams, narrow_grid, |p| p.slots);
}

impl Qwen4Skinny {
    launcher!(
        /// `p.rows` rows of `p.x` through the weight `p.w`.
        skinny, skinny, SkinnyParams, skinny_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Skinny::skinny`] with each stage's blocks of K last first: not the
        /// product's order, for the device test alone.
        skinny_reordered, skinny_reordered, SkinnyParams, skinny_grid, |p| p.rows);
    launcher!(
        /// The mixer's up projection of `p.act.rows` rows with its activations and block
        /// input.
        mixer_up, mixer, MixerUpParams, mixer_up_grid, |p| p.act.rows);
    launcher!(
        /// The router's logits, `p.gemm.rows` rows of `p.gemm.x` through `p.gemm.w`, and
        /// the router over them; `p.done` is zero before and after.
        skinny_route, route, SkinnyRouteParams, skinny_route_grid, |p| p.gemm.rows);
}

impl Qwen4Index {
    launcher!(
        /// The rows' raw index keys into the X region.
        index_raw, index_raw, IndexKeyParams, index_raw_grid, |p| p.rows);
    launcher!(
        /// The group keys the rows close, after [`Qwen4Index::index_raw`] over the same rows.
        index_compress, index_compress, IndexKeyParams, index_compress_grid, |p| p.rows);
    launcher!(
        /// The rows' scores of their complete groups, 16 lanes a group.
        index_score_lanes, index_score, IndexScoreParams, index_score_grid, |p| p.rows);
    launcher!(
        /// [`Qwen4Index::index_score_lanes`]'s bits, four threads a group at four 128-wide
        /// heads, otherwise one thread a group.
        index_score_groups, index_score_groups, IndexScoreParams, index_score_groups_grid,
        |p| p.rows);

    /// The rows' scores of their complete groups in the form for their rows: 16 lanes a
    /// group below [`SCORE_GROUPS_ROWS`], the cooperative many-row form from it
    /// ([`index_score_takes_groups`]).
    ///
    /// # Safety
    ///
    /// [`Qwen4Index::index_score_lanes`]'s.
    pub unsafe fn index_score(&self, gpu: &Gpu, p: &IndexScoreParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe {
            if index_score_takes_groups(p) {
                self.index_score_groups(gpu, p)
            } else {
                self.index_score_lanes(gpu, p)
            }
        }
    }
    launcher!(
        /// The scores with each group's lanes summed in another tree: not the indexer's
        /// arithmetic, for the device test that the pairing shows.
        index_score_mispaired, index_score_mispaired, IndexScoreParams, index_score_grid,
        |p| p.rows);
    launcher!(
        /// The groups each row reads, after [`Qwen4Index::index_score`].
        index_select, index_select, IndexSelectParams, index_select_grid, |p| p.rows);
    launcher!(
        /// Each row's pages of the keys its selection names, after
        /// [`Qwen4Index::index_select`]: FA2's page list, and the exact attention's.
        list_pages, list_pages, ListPagesParams, list_pages_grid, |p| p.rows);
    launcher!(
        /// The exact attention of each row over the keys of its pages read in place,
        /// after [`Qwen4Index::list_pages`].
        attend_pages, attend_pages, AttendPagesParams, attend_pages_grid, |p| p.rows);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_blocks_are_the_launchs_choice_up_to_its_tiles() {
        let p = MoeNarrowParams {
            w_map: [0; 128],
            a_map: [0; 128],
            w_scales: 1,
            a_scales: 2,
            out: 3,
            ends: 4,
            status: 5,
            n: 1024,
            k: 2048,
            out_stride: 1024,
            m_pad: 64,
            experts: 256,
            slots: 3,
            ctas: 24,
        };
        assert_eq!(narrow_grid(&p).unwrap(), [24, 1, 1]);
        assert_eq!(
            narrow_grid(&MoeNarrowParams { ctas: 1, ..p }).unwrap(),
            [1, 1, 1]
        );
        assert!(narrow_grid(&MoeNarrowParams { ctas: 0, ..p }).is_err());
        assert!(narrow_grid(&MoeNarrowParams { ctas: 25, ..p }).is_err());
        // Two accumulators of 16 K-blocks fill the tensor memory's columns.
        assert!(narrow_grid(&MoeNarrowParams { k: 2176, ..p }).is_err());
    }

    #[test]
    fn the_fused_mixer_takes_what_its_stages_hold() {
        let p = MixerUpParams {
            act: MixActParams {
                parts: 1,
                beta: 2,
                rows: 1,
                rank: 256,
                inject: 4,
                streams: 4,
                beta_stride: 4,
                splits: 16,
                part_rows: 1,
                ..MixActParams::default()
            },
            out: MixOutParams {
                hn: 3,
                x: 4,
                rows: 1,
                streams: 4,
                hidden: 2048,
                hn_stride: 8192,
                x_stride: 2048,
                ..MixOutParams::default()
            },
            w: 5,
        };
        // Four warps of four elements of each stream.
        assert_eq!(mixer_up_grid(&p).unwrap(), [128, 1, 1]);
        let streams = |s: u32, hidden: u32| MixerUpParams {
            act: MixActParams {
                streams: s,
                ..p.act
            },
            out: MixOutParams {
                streams: s,
                hidden,
                hn_stride: s * hidden,
                ..p.out
            },
            ..p
        };
        assert_eq!(mixer_up_grid(&streams(3, 203)).unwrap(), [11, 1, 1]);
        assert_eq!(mixer_up_grid(&streams(8, 40)).unwrap(), [5, 1, 1]);
        let rows = |r: u32| MixerUpParams {
            act: MixActParams {
                rows: r,
                part_rows: r,
                ..p.act
            },
            out: MixOutParams { rows: r, ..p.out },
            ..p
        };
        assert!(mixer_up_grid(&rows(MIXER_UP_ROWS)).is_ok());
        assert!(mixer_up_grid(&rows(MIXER_UP_ROWS + 1)).is_err());
        for (rank, ok) in [
            (16, true),
            (192, true),
            (MIXER_UP_RANK + 16, false),
            (100, false),
        ] {
            let q = MixerUpParams {
                act: MixActParams { rank, ..p.act },
                ..p
            };
            assert_eq!(mixer_up_grid(&q).is_ok(), ok, "rank {rank}");
        }
        let a = MixerUpParams {
            act: MixActParams { a: 6, ..p.act },
            ..p
        };
        assert!(mixer_up_grid(&a).is_err(), "a written");
        let u = MixerUpParams {
            out: MixOutParams { u: 6, ..p.out },
            ..p
        };
        assert!(mixer_up_grid(&u).is_err(), "u written");
        let mismatched = MixerUpParams {
            out: MixOutParams { rows: 2, ..p.out },
            ..p
        };
        assert!(mixer_up_grid(&mismatched).is_err());
    }

    fn gate() -> NgramGateParams {
        NgramGateParams {
            key: 1,
            value: 2,
            h: 3,
            norm_key: 4,
            norm_query: 5,
            norm_conv: 6,
            window: 7,
            g: 8,
            conv: 9,
            rows: 5,
            streams: 4,
            hidden: 2048,
            key_stride: 8192,
            value_stride: 2048,
            h_stride: 8192,
            g_stride: 8192,
            taps: 4,
            dilation: 3,
            eps: 1e-6,
        }
    }

    #[test]
    fn dn_norm_rejects_width_overflow() {
        let p = DnNormParams {
            o: 1,
            z: 2,
            weight: 3,
            out: 4,
            rows: 1,
            v_heads: 0x0200_0000,
            v_dim: 128,
            z_stride: 1,
            eps: 1e-6,
            reserved: 0,
        };
        for z_stride in [1, u32::MAX] {
            assert!(dn_norm_grid(&DnNormParams { z_stride, ..p }).is_err());
        }
        let p = DnNormParams {
            v_heads: p.v_heads - 1,
            z_stride: u32::MAX - 127,
            ..p
        };
        assert!(dn_norm_grid(&p).is_ok());
        assert!(
            dn_norm_grid(&DnNormParams {
                z_stride: p.z_stride - 1,
                ..p
            })
            .is_err()
        );
    }

    #[test]
    fn ngram_grids_reject_tap_offset_overflow() {
        for taps in 1..=TAPS_MAX {
            let max_dilation = u32::MAX / (taps - 1).max(1);
            let gate = NgramGateParams {
                taps,
                dilation: max_dilation,
                ..gate()
            };
            let inject = NgramInjectParams {
                conv: 1,
                window: 2,
                conv_w: 3,
                g: 4,
                h: 5,
                rows: 1,
                width: 128,
                g_stride: 128,
                h_stride: 128,
                taps,
                dilation: max_dilation,
            };
            assert!(ngram_gate_grid(&gate).is_ok(), "{taps} taps at the limit");
            assert!(
                ngram_inject_grid(&inject).is_ok(),
                "{taps} taps at the limit"
            );
            if let Some(dilation) = max_dilation.checked_add(1) {
                assert!(
                    ngram_gate_grid(&NgramGateParams { dilation, ..gate }).is_err(),
                    "{taps} taps past the limit"
                );
                assert!(
                    ngram_inject_grid(&NgramInjectParams { dilation, ..inject }).is_err(),
                    "{taps} taps past the limit"
                );
            }
        }
    }

    #[test]
    fn grids_are_functions_of_the_counts_and_widths() {
        assert_eq!(ngram_gate_grid(&gate()).unwrap(), [4, 5, 1]);
        let wide = NgramGateParams {
            hidden: HIDDEN_MAX + 1,
            ..gate()
        };
        assert!(ngram_gate_grid(&wide).is_err());
        let taps = NgramGateParams {
            taps: TAPS_MAX + 1,
            ..gate()
        };
        assert!(ngram_gate_grid(&taps).is_err());
        let mix = MixInParams {
            h: 1,
            norm: 2,
            hn: 3,
            rows: 7,
            streams: 4,
            hidden: 2048,
            h_stride: 8192,
            hn_stride: 8192,
            eps: 1e-6,
            ..MixInParams::default()
        };
        assert_eq!(mix_in_grid(&mix).unwrap(), [4, 7, 1]);
        assert_eq!(mix_in_vec_grid(&mix).unwrap(), [7, 1, 1]);
        assert!(
            mix_in_grid(&MixInParams { hn: 0, ..mix }).is_err(),
            "neither a combine nor a norm"
        );
        assert!(mix_in_grid(&MixInParams { source: 3, ..mix }).is_err());
        let norm = DnNormParams {
            o: 1,
            z: 2,
            weight: 3,
            out: 4,
            rows: 3,
            v_heads: 32,
            v_dim: 128,
            z_stride: 4096,
            eps: 1e-6,
            reserved: 0,
        };
        assert_eq!(dn_norm_grid(&norm).unwrap(), [24, 1, 1]);
        let route = RouteParams {
            logits: 1,
            experts: 2,
            weights: 3,
            rows: 300,
            num_experts: 256,
            top_k: 8,
            logits_stride: 256,
            norm_topk: 1,
            reserved: 0,
        };
        assert_eq!(route_grid(&route).unwrap(), [300, 1, 1]);
        assert!(route_grid(&RouteParams { top_k: 17, ..route }).is_err());
        assert!(
            route_grid(&RouteParams {
                num_experts: 257,
                logits_stride: 257,
                ..route
            })
            .is_err()
        );
        let finalize = MoeFinalizeParams {
            h: 1,
            y: 2,
            row_of: 3,
            weights: 4,
            z: 5,
            gate: 6,
            beta: 7,
            norm: 8,
            hn: 9,
            status: 10,
            rows: 1,
            streams: 4,
            hidden: 2048,
            top_k: 8,
            h_stride: 8192,
            y_stride: 2048,
            z_stride: 2048,
            gate_stride: 1,
            beta_stride: 4,
            hn_stride: 8192,
            m_pad: 128,
            eps: 1e-6,
        };
        // A cluster of four a row; a block a row in the many-row and vector forms.
        for rows in [1, 15, 16, 256] {
            assert_eq!(
                moe_finalize_grid(&MoeFinalizeParams { rows, ..finalize }).unwrap(),
                [4, rows, 1]
            );
            assert_eq!(
                moe_finalize_rows_grid(&MoeFinalizeParams { rows, ..finalize }).unwrap(),
                [rows, 1, 1]
            );
            assert_eq!(
                moe_finalize_vec_grid(&MoeFinalizeParams { rows, ..finalize }).unwrap(),
                [rows, 1, 1]
            );
        }
        let expert = Lin8ExpertParams {
            a: 1,
            a_scales: 2,
            w: 3,
            w_scales: 4,
            row_of: 5,
            experts: 6,
            out: 7,
            status: 8,
            pairs: 17,
            n: 1024,
            k: 2048,
            m_pad: 4096,
            out_stride: 1024,
            num_experts: 256,
        };
        assert_eq!(lin8_expert_grid(&expert).unwrap(), [8, 3, 1]);
        assert!(lin8_expert_grid(&Lin8ExpertParams { k: 2000, ..expert }).is_err());
        let key = IndexKeyParams {
            raw: 1,
            x: 2,
            tables: 3,
            positions: 4,
            norm: 5,
            rope_cos: 6,
            rope_sin: 7,
            status: 8,
            rows: 300,
            dim: 128,
            raw_stride: 640,
            table_stride: 64,
            layer: 3,
            layers: 10,
            block_size: 64,
            group: 4,
            rotary: 64,
            eps: 1e-6,
            row_table: 9,
        };
        assert_eq!(index_raw_grid(&key).unwrap(), [1, 300, 1]);
        assert!(
            index_raw_grid(&IndexKeyParams {
                row_table: 0,
                ..key
            })
            .is_err()
        );
        assert_eq!(index_compress_grid(&key).unwrap(), [key.rows, 1, 1]);
        assert!(
            index_raw_grid(&IndexKeyParams {
                block_size: 66,
                ..key
            })
            .is_err()
        );
        assert!(index_raw_grid(&IndexKeyParams { dim: 129, ..key }).is_err());
        let score = IndexScoreParams {
            q: 1,
            x: 2,
            tables: 3,
            positions: 4,
            scores: 5,
            status: 6,
            rows: 7,
            heads: 4,
            dim: 128,
            q_stride: 512,
            table_stride: 64,
            layer: 0,
            layers: 10,
            block_size: 64,
            group: 4,
            score_stride: 1000,
            root: 128f32.sqrt(),
            budget: 0,
            row_table: 7,
        };
        assert!(
            index_score_grid(&IndexScoreParams {
                row_table: 0,
                ..score
            })
            .is_err()
        );
        // Sixteen groups a block: 63 blocks cover 1,000 groups, under the launch's 1,024
        // at 7 rows (147 a row); at 1,000 rows four a row (each block takes its row's
        // groups in turn).
        assert_eq!(index_score_grid(&score).unwrap(), [63, 7, 1]);
        assert_eq!(
            index_score_grid(&IndexScoreParams {
                score_stride: 40,
                ..score
            })
            .unwrap(),
            [3, 7, 1]
        );
        assert_eq!(
            index_score_grid(&IndexScoreParams {
                score_stride: 9000,
                ..score
            })
            .unwrap(),
            [147, 7, 1]
        );
        assert_eq!(
            index_score_grid(&IndexScoreParams {
                score_stride: 9000,
                rows: 1000,
                ..score
            })
            .unwrap(),
            [4, 1000, 1]
        );
        // The heads do not change the grid.
        assert_eq!(
            index_score_grid(&IndexScoreParams {
                heads: 16,
                q_stride: 16 * 128,
                rows: 1,
                ..score
            })
            .unwrap(),
            [63, 1, 1]
        );
        assert!(
            index_score_grid(&IndexScoreParams {
                q_stride: 511,
                ..score
            })
            .is_err()
        );
        // The many-row form, a group a thread: 4 blocks cover 1,000 groups at 7 rows,
        // and its keys read from 16-byte boundaries.
        let aligned = IndexScoreParams { x: 16, ..score };
        assert_eq!(index_score_groups_grid(&aligned).unwrap(), [4, 7, 1]);
        assert_eq!(
            index_score_groups_grid(&IndexScoreParams {
                score_stride: 9000,
                ..aligned
            })
            .unwrap(),
            [36, 7, 1]
        );
        for bad in [
            IndexScoreParams {
                dim: 124,
                ..aligned
            },
            IndexScoreParams { x: 24, ..aligned },
        ] {
            assert!(index_score_groups_grid(&bad).is_err());
            assert!(index_score_grid(&bad).is_ok());
            assert!(!index_score_takes_groups(&IndexScoreParams {
                rows: SCORE_GROUPS_ROWS,
                ..bad
            }));
        }
        let select = IndexSelectParams {
            scores: 1,
            positions: 2,
            groups: 3,
            counts: 4,
            status: 5,
            rows: 9,
            group: 4,
            budget: 512,
            score_stride: 1000,
            list_stride: 513,
            reserved: 0,
        };
        assert_eq!(index_select_grid(&select).unwrap(), [9, 1, 1]);
        assert!(
            index_select_grid(&IndexSelectParams {
                list_stride: 512,
                ..select
            })
            .is_err()
        );
        assert!(dn_norm_grid(&DnNormParams { v_dim: 129, ..norm }).is_err());
    }

    #[test]
    fn quantisers_refuse_unaligned_lanes() {
        let gather = QuantGatherParams {
            x: 256,
            row_of: 8,
            codes: 512,
            scales: 16,
            status: 24,
            rows: 2,
            k: 128,
            top_k: 8,
            x_stride: 132,
            m_pad: 32,
            reserved: 0,
        };
        assert!(quant_gather_grid(&gather).is_ok());
        for bad in [
            QuantGatherParams {
                x_stride: 129,
                ..gather
            },
            QuantGatherParams { x: 260, ..gather },
            QuantGatherParams {
                codes: 514,
                ..gather
            },
        ] {
            assert!(quant_gather_grid(&bad).is_err(), "{bad:?}");
        }
        let swiglu = SwigluQuantParams {
            gu: 256,
            row_of: 8,
            codes: 512,
            scales: 16,
            status: 24,
            pairs: 2,
            inter: 128,
            gu_stride: 256,
            m_pad: 32,
        };
        assert!(swiglu_quant_grid(&swiglu).is_ok());
        assert!(
            swiglu_quant_grid(&SwigluQuantParams {
                codes: 514,
                ..swiglu
            })
            .is_err()
        );
    }

    #[test]
    fn group_arrays_grid_refuses_what_the_grouped_gemm_cannot_run() {
        let gemm = GroupGemm {
            w: 1 << 20,
            w_scales: 2 << 20,
            a: 3 << 20,
            a_scales: 4 << 20,
            out: 5 << 20,
            arrays: 6 << 20,
            n: 1024,
            k: 2048,
            out_stride: 1024,
            reserved: 0,
        };
        let p = MoeGroupsParams {
            ends: 16,
            status: 32,
            gemm: [gemm, GroupGemm::default()],
            experts: 256,
            m_pad: 512,
            gemms: 1,
            reserved: 0,
        };
        assert_eq!(moe_groups_grid(&p).unwrap(), [2, 1, 1]);
        let two = MoeGroupsParams {
            gemm: [gemm; 2],
            gemms: 2,
            ..p
        };
        assert_eq!(moe_groups_grid(&two).unwrap(), [2, 2, 1]);
        // The quantiser's blocks (a 2,048-wide row is 16 items, four a block), then
        // the arrays' two blocks for each GEMM.
        let gather = QuantGatherParams {
            x: 256,
            row_of: 8,
            codes: 512,
            scales: 16,
            status: 24,
            rows: 1,
            k: 2048,
            top_k: 8,
            x_stride: 2048,
            m_pad: 512,
            reserved: 0,
        };
        let fused = GatherGroupsParams {
            gather,
            groups: two,
        };
        assert_eq!(quant_gather_groups_grid(&fused).unwrap(), [8, 1, 1]);
        let rows = |rows| GatherGroupsParams {
            gather: QuantGatherParams { rows, ..gather },
            ..fused
        };
        assert_eq!(quant_gather_groups_grid(&rows(0)).unwrap(), [4, 1, 1]);
        assert_eq!(quant_gather_groups_grid(&rows(3)).unwrap(), [16, 1, 1]);
        assert!(
            quant_gather_groups_grid(&GatherGroupsParams {
                groups: MoeGroupsParams { gemms: 0, ..two },
                ..fused
            })
            .is_err()
        );
        assert!(
            quant_gather_groups_grid(&GatherGroupsParams {
                gather: QuantGatherParams { x: 260, ..gather },
                ..fused
            })
            .is_err()
        );
        let with = |g: GroupGemm| MoeGroupsParams {
            gemm: [g, GroupGemm::default()],
            ..p
        };
        for bad in [
            MoeGroupsParams { gemms: 0, ..p },
            MoeGroupsParams { gemms: 3, ..p },
            MoeGroupsParams { m_pad: 0, ..p },
            MoeGroupsParams { status: 0, ..p },
            // A GEMM past `gemms` must be empty.
            MoeGroupsParams {
                gemm: [gemm; 2],
                ..p
            },
            with(GroupGemm { k: 2000, ..gemm }),
            with(GroupGemm { n: 1000, ..gemm }),
            with(GroupGemm {
                out_stride: 1020,
                ..gemm
            }),
            with(GroupGemm {
                arrays: (6 << 20) + 8,
                ..gemm
            }),
            with(GroupGemm {
                a: (3 << 20) + 8,
                ..gemm
            }),
            with(GroupGemm { out: 0, ..gemm }),
        ] {
            assert!(moe_groups_grid(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn list_grids_refuse_views_the_bodies_cannot_read() {
        let pages = ListPagesParams {
            groups: 1,
            counts: 2,
            positions: 3,
            tables: 4,
            indptr: 5,
            indices: 6,
            rows: 5,
            list_stride: 514,
            table_stride: 100,
            group: 4,
            key_off: 0,
            page_size: 4,
            block_size: 64,
            layers: 3,
            status: 7,
            row_table: 8,
        };
        assert_eq!(list_pages_grid(&pages).unwrap(), [5, 1, 1]);
        assert!(
            list_pages_grid(&ListPagesParams {
                row_table: 0,
                ..pages
            })
            .is_err()
        );
        let drafter = ListPagesParams {
            key_off: 1,
            page_size: 1,
            layers: 1,
            ..pages
        };
        assert!(list_pages_grid(&drafter).is_ok());
        for bad in [
            // A page whose keys would straddle groups, blocks or the key offset.
            ListPagesParams {
                page_size: 8,
                ..pages
            },
            ListPagesParams {
                block_size: 66,
                ..pages
            },
            ListPagesParams {
                key_off: 1,
                ..pages
            },
            ListPagesParams {
                page_size: 0,
                ..pages
            },
            ListPagesParams { group: 0, ..pages },
            ListPagesParams {
                group: 17,
                page_size: 1,
                ..pages
            },
            ListPagesParams { layers: 0, ..pages },
            ListPagesParams {
                list_stride: 0,
                ..pages
            },
            ListPagesParams {
                table_stride: 0,
                ..pages
            },
            ListPagesParams { indptr: 0, ..pages },
            ListPagesParams { status: 0, ..pages },
        ] {
            assert!(list_pages_grid(&bad).is_err(), "{bad:?}");
        }
        let attend = AttendPagesParams {
            q: 1,
            o: 2,
            k_base: 3,
            v_base: 4,
            indptr: 5,
            indices: 6,
            last_page_len: 7,
            scores: 8,
            status: 9,
            pool_rows: 1 << 20,
            rows: 3,
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            k_page_stride: 4 * 512,
            v_page_stride: 4 * 512,
            page_size: 4,
            list_cap: 2052,
            scale: 0.0625,
            reserved: 0,
        };
        assert_eq!(attend_pages_grid(&attend).unwrap(), [16, 3, 1]);
        for bad in [
            AttendPagesParams {
                kv_heads: 3,
                ..attend
            },
            AttendPagesParams {
                head_dim: 257,
                k_page_stride: 4 * 2 * 257,
                v_page_stride: 4 * 2 * 257,
                ..attend
            },
            // Pages not of consecutive pool rows.
            AttendPagesParams {
                k_page_stride: 8 * 512,
                ..attend
            },
            AttendPagesParams {
                v_page_stride: 8 * 512,
                ..attend
            },
            AttendPagesParams {
                k_page_stride: 8 * 512,
                v_page_stride: 8 * 512,
                ..attend
            },
            AttendPagesParams {
                page_size: 0,
                ..attend
            },
            AttendPagesParams {
                list_cap: 0,
                ..attend
            },
            AttendPagesParams {
                scores: 0,
                ..attend
            },
            AttendPagesParams {
                scale: f32::NAN,
                ..attend
            },
            AttendPagesParams {
                reserved: 1,
                ..attend
            },
        ] {
            assert!(attend_pages_grid(&bad).is_err(), "{bad:?}");
        }
    }

    /// The fused router runs on the skinny GEMM's grid, and only over the BF16 rows of one
    /// range of K the GEMM writes, read whole as the router's logits, with a count word.
    #[test]
    fn the_fused_router_reads_the_gemms_rows() {
        let gemm = SkinnyParams {
            x: 1,
            w: 2,
            out: 3,
            rows: SKINNY_ROWS,
            n: 300,
            k: 2048,
            splits: 1,
            out_f32: 0,
            reserved: 0,
        };
        let route = RouteParams {
            logits: 3,
            experts: 4,
            weights: 5,
            rows: SKINNY_ROWS,
            num_experts: 256,
            top_k: 8,
            logits_stride: 300,
            norm_topk: 1,
            reserved: 0,
        };
        let p = SkinnyRouteParams {
            gemm,
            route,
            done: 6,
            reserved: 0,
        };
        assert_eq!(skinny_route_grid(&p).unwrap(), [19, 1, 1]);
        let more = SkinnyRouteParams {
            gemm: SkinnyParams {
                rows: SKINNY_ROWS + 1,
                ..gemm
            },
            route: RouteParams {
                rows: SKINNY_ROWS + 1,
                ..route
            },
            ..p
        };
        let f32_out = SkinnyRouteParams {
            gemm: SkinnyParams { out_f32: 1, ..gemm },
            ..p
        };
        let split = SkinnyRouteParams {
            gemm: SkinnyParams {
                splits: 2,
                out_f32: 1,
                ..gemm
            },
            ..p
        };
        let elsewhere = SkinnyRouteParams {
            route: RouteParams { logits: 7, ..route },
            ..p
        };
        let stride = SkinnyRouteParams {
            route: RouteParams {
                logits_stride: 320,
                ..route
            },
            ..p
        };
        let fewer = SkinnyRouteParams {
            route: RouteParams { rows: 7, ..route },
            ..p
        };
        let no_count = SkinnyRouteParams { done: 0, ..p };
        let too_many = SkinnyRouteParams {
            route: RouteParams {
                num_experts: 301,
                ..route
            },
            ..p
        };
        for bad in [
            more, f32_out, split, elsewhere, stride, fewer, no_count, too_many,
        ] {
            assert!(skinny_route_grid(&bad).is_err(), "{bad:?}");
        }
    }
}
