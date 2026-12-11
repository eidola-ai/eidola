//! [`Qwen4CudaExecutor`]: the serving core's [`Executor`] for Qwen4 on a [`Qwen4Device`],
//! in the exact profile.
//!
//! It reproduces `eidola-engine-cpu`'s `Qwen4CpuExecutor` step for step: the same
//! maintenance, the same rows, the same state images byte for byte, and the same logits
//! bit for bit. A step runs in these stages, each batched over the step's rows
//! ([`program`], the per-pass tables built by [`plan`]):
//!
//! 1. Maintenance in order, then table updates; the rows checked, and each row's source
//!    fixed (its slot's live image, or its base buffer, folded over the kept positions
//!    from there to its `context_len`).
//! 2. With drafting, **the drafter at each drafting row's host position** `p` (a drafting
//!    row has one host token), from the target's streams at `p - 1` kept by an earlier
//!    step; the first drafts drawn.
//! 3. The draft chain, depth by depth over the drafting rows, each depth's drafts drawn on
//!    the device into the target's table. The first draft, for `p + 1`, is drawn from
//!    the drafter's logits with the row's own sampling parameters at that position, the
//!    shared sampler's draw with the uniform the target's sample there uses
//!    (`sampling::propose`; greedy rows: the argmax); the deeper drafts are the
//!    drafter's argmax.
//! 4. **The target over every row's host tokens and drafts**, in one pass: per DeltaNet
//!    layer the recurrence from each row's source, storing every named state write and
//!    the state after the host tokens (not the drafts) into the slot's live image; per
//!    n-gram injection its convolution history the same way; the attention layers' KV and
//!    indexer keys into the slot's pages, the drafts' in the positions reserved for them.
//!    The head over every sampled row's last host position and every draft.
//! 5. With drafting, the drafter over every other row's host positions from 1 (the token
//!    at `s`, the target's streams at `s - 1`); the boundary taps and the kept streams at
//!    `p`.
//! 6. Plain draws and chain acceptance, read back with the status word.
//! 7. The drafter's canonical rows at the accepted drafts, and the drafts' taps and kept
//!    streams.
//!
//! The reference runs the target over the host tokens before the drafter and over the
//! drafts after it. Each value is a function of the same inputs in either order, so the
//! state images, the KV and the logits are the same bits; the drafter at a drafting row's
//! position reads only streams an earlier step kept.
//!
//! No pass's table depends on the device, so an eager step launches each pass as soon as
//! its table is built and uploaded, and builds the next pass's table while the device runs
//! it ([`Qwen4CudaExecutor::set_overlap`]; off, every table is built first and uploaded
//! once). The passes run on the stream without the host waiting between them, the step's
//! one read-back being stage 6's. Stage 7 is queued after it and left running: the step
//! returns, and the next read of the status word reports it.
//!
//! **Decode rungs.** A uniform decode step (every row one host token, sampled, every row
//! drafting alike) is padded to a rung of the ladder ([`crate::mimo::draft::draft_ladders`]):
//! padding rows on the pad slot ([`Qwen4CudaExecutor::pad_slot`]), every list that varies
//! with the rows' positions padded with inert items to what the rung reserves
//! ([`plan::RungCaps`]), the tables in the rung's own table. Every launch of such a step is
//! then the rung's: the program of the rung's first step, which every later step's must
//! equal (one that does not runs eagerly). The rung's launches run directly
//! ([`DecodePath::Direct`]), or replay the graphs captured over them
//! ([`DecodePath::Replay`]), recaptured whenever a scratch buffer has moved. Padding rows
//! write and read only the pad slot and the pad block, and their draws read the first
//! row's logits, so a real row's values are the same on every path.
//!
//! **Chunked spans.** In the fast profile with [`Qwen4CudaExecutorConfig::span_hybrid`],
//! the executor declares a chunk grid of [`CHUNK`] positions
//! ([`Executor::chunk_grid`]), and the engine marks the rows of each request's chunked
//! prompt spans. Such a row starts on the grid, from its source with nothing folded,
//! stores its state only at grid points and its end, and never drafts; per DeltaNet layer
//! its positions go to the chunked forward ([`super::gdn_chunk`]) as one piece, read
//! where the staging left them, while every other row's go to the serial recurrence. The
//! two launches write disjoint outputs and states, so with
//! [`Qwen4CudaExecutorConfig::dn_overlap`] the recurrence runs on a side stream beside
//! the chunked forward ([`super::device::Qwen4Kernels::q4_fork`]) with the same bits. A chunked piece's
//! values depend only on its positions and the state at its grid point, not on how the
//! step was cut or batched. Steps with chunked rows never run on a decode rung.

#[path = "plan.rs"]
mod plan;
#[path = "program.rs"]
mod program;
#[path = "scratch.rs"]
mod scratch;
#[path = "seats.rs"]
mod seats;

pub use scratch::{ScratchBound, scratch_bound};

use std::collections::{HashMap, HashSet};

use eidola_engine::executor::{
    Executor, ExecutorError, SeqEntry, Slot, StateRow, StateWrite, StepInput, StepOutput,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{
    AttentionKind, Bucket, Coverage, KvGroupSpec, KvRole, ModelSpec, NULL_BLOCK, NULL_STATE,
    StateGroupSpec, StateSpec,
};
use eidola_engine_model::qwen4::config::LayerKind;
use eidola_engine_model::qwen4::ngram::advance_context;
use eidola_engine_model::qwen4::{Qwen4Config, Qwen4Model};

use super::abi::{HIDDEN_MAX, TAPS_MAX};
use super::cutlass::{bf16_form_in, bf16_kind_in};
use super::device::Qwen4Device;
use super::gdn_chunk::{self, CHUNK};
use super::host_times::{HostTimes, IDLE_BETWEEN, Stage};
use super::weights::{Bf16W, BlockW, DevWeights, LayerW, MixerW};
use crate::deltanet::KEY_DIM;
pub use crate::live_state::StateStrategy;
use crate::live_state::{SlotRec, Src, source};
use crate::memory::{Alloc, HostAlloc, IdleTimes};
use crate::mimo::attention::{PassCaps, Reduction};
use crate::mimo::gemm::{GemmArgs, GemmKind};
use crate::mimo::graph::PAD_TOKEN;
pub use crate::mimo::graph::{CudaGraphs, DecodePath};
use crate::pools::{KvPool, Maintained, Plane, PoolCounts, Pools};
use crate::qwen::QwenProfile;
use crate::qwen::abi::{NORM_MAX, ROPE_MAX};
use crate::rungs::DecodeStats;
use crate::{CudaError, Result, narrow};
use plan::{DraftRow, DrafterCaps, LANE, ListCaps, Op, Program, Run, RungCaps, TargetCaps};
use program::{B, Need, Scratch, Words, buf};

/// KV group of the target's attention layers.
const TARGET: usize = 0;
/// KV group of the drafter's layer, when drafting.
const DRAFTER: usize = 1;

/// Blocks the padding rows' positions span, at most: a padding row sits at `K`, its
/// drafts up to `2K`, the drafter's keys one later.
fn pad_blocks(block_size: u32, k: u32) -> u32 {
    (2 * k + 1) / block_size + 1
}

/// Executor configuration: memory geometry, drafting and the state strategy, as the
/// reference executor's (`Qwen4CpuExecutorConfig`) plus [`StateStrategy`].
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4CudaExecutorConfig {
    pub block_size: u32,
    /// Physical blocks per KV group, including the null block 0.
    pub num_blocks: u32,
    /// Host-tier blocks per KV group, including the null block 0; 0 for none.
    pub host_blocks: u32,
    /// State buffers, including the reserved zero state 0.
    pub state_buffers: u32,
    /// Host-tier state buffers, including a reserved buffer 0; 0 for none.
    pub host_state_buffers: u32,
    pub num_state_slots: u32,
    pub max_model_len: u32,
    pub buckets: Vec<Bucket>,
    pub draft_tokens: u32,
    pub sampleable_vocab_size: u32,
    pub strategy: StateStrategy,
    /// The fast profile's split BF16 projections by weight shape `(n, k)`
    /// ([`super::cutlass::bf16_kind_in`]); the model's are
    /// [`super::cutlass::BF16_SPLITS`].
    pub bf16_splits: Vec<((u32, u32), u32)>,
    /// Whether uniform decode steps replay graphs (each rung's captured at its first
    /// step). The device must capture its launches ([`super::device::Qwen4Kernels::q4_graphs`]).
    pub graphs: CudaGraphs,
    /// Records each drafting row's drafts and the drafter's logits each was drawn from
    /// ([`Qwen4CudaExecutor::take_records`]), for the tests against the reference
    /// executor's records.
    pub record: bool,
    /// Runs requests' chunked prompt spans on the chunked DeltaNet forward (the module's
    /// "Chunked spans"): the fast profile only, with the live state strategy, a block size
    /// dividing [`CHUNK`] and the DeltaNet's widths the chunked forward takes.
    pub span_hybrid: bool,
    /// With [`Self::span_hybrid`], runs the serial recurrence on a side stream beside the
    /// chunked forward in steps that have both.
    pub dn_overlap: bool,
}

/// One drafting row of one step (with [`Qwen4CudaExecutorConfig::record`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4DraftRecord {
    pub slot: Slot,
    pub drafts: Vec<u32>,
    /// The drafter's logits each draft was drawn from, one row per draft.
    pub chain_logits: Vec<Vec<f32>>,
}

/// The model's dimensions, as the kernels take them.
#[derive(Clone, Debug)]
struct Dims {
    hidden: u32,
    streams: u32,
    rank: u32,
    vocab: u32,
    eps: f32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary: u32,
    scale: f32,
    k_heads: u32,
    v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    ix_heads: u32,
    ix_dim: u32,
    group: u32,
    budget: u32,
    experts: u32,
    top_k: u32,
    inter: u32,
    shared: u32,
    norm_topk: bool,
    ngram_size: u32,
    ng_heads_per: u32,
    ng_head_dim: u32,
    ng_width: u32,
    ng_taps: u32,
    ng_hist: u32,
    reset_token: u32,
    dn_layers: usize,
    injections: usize,
    /// Groups a sequence's tables cover.
    groups: u32,
    /// The widest stacked projection.
    proj: u32,
}

impl Dims {
    fn sw(&self) -> u32 {
        self.streams * self.hidden
    }
    fn value_dim(&self) -> u32 {
        self.v_heads * self.v_dim
    }
    fn conv_dim(&self) -> u32 {
        2 * self.k_heads * self.k_dim + self.value_dim()
    }
    fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }
    /// f32 values of one DeltaNet layer in a state image: the conv history, then `S`.
    fn layer_floats(&self) -> usize {
        3 * self.conv_dim() as usize + (self.v_heads * self.k_dim * self.v_dim) as usize
    }
    /// Bytes before the n-gram part of an image.
    fn ngram_offset(&self) -> usize {
        self.dn_layers * self.layer_floats() * 4
    }
    fn data_bytes(&self) -> usize {
        self.ngram_offset() + self.injections * (self.ng_hist * self.sw()) as usize * 4
    }
    fn table_width(&self) -> u32 {
        self.groups
    }
    /// A selection's most groups: the budget and the open group.
    fn list_stride(&self) -> u32 {
        self.budget + 1
    }
    /// A selection's most positions.
    fn list_cap(&self) -> u32 {
        self.list_stride() * self.group
    }
    fn proj_max(&self) -> usize {
        self.proj as usize
    }
}

/// The CUDA executor for Qwen4.
pub struct Qwen4CudaExecutor<D: Qwen4Device> {
    dev: D,
    cfg: Qwen4CudaExecutorConfig,
    spec: ModelSpec,
    dims: Dims,
    weights: DevWeights,
    /// The KV groups (each with its indexer keys, the drafter's with its taps), the state
    /// buffers and their host tier.
    pools: Pools,
    /// Live images, one per slot.
    live: Alloc,
    /// Tails, per DeltaNet layer `[slot][cap]` rows: the raw conv inputs (`conv_dim` f32)
    /// and the `a`, `b` rows (`2 · v_heads` f32); per injection `[slot][cap]` rows of its
    /// convolution's input (`streams · hidden` f32).
    tails_conv: Alloc,
    tails_ab: Alloc,
    tails_ng: Alloc,
    tail_cap: u32,
    /// Kept streams: per slot `[k + 1][streams · hidden]` BF16.
    hiddens: Alloc,
    /// The fused router's count of its finished blocks (`SkinnyRouteParams::done`): zero
    /// from its allocation, and each launch leaves it zero. Its own allocation, so that
    /// no pass's scratch layout moves it.
    done: Alloc,
    /// `[slot][group][logical block]`.
    tables: Vec<Vec<Vec<u32>>>,
    /// Every seat's page and KV tables on the device, kept equal to `tables`.
    seat_tables: seats::SeatTables,
    slots: Vec<SlotRec>,
    steps: u64,
    scratch: Scratch,
    /// Whether the device computes the fast profile: its dense linears on CUTLASS.
    fast: bool,
    /// f32 values a row of the widest split product takes (the fast profile's).
    parts_width: usize,
    /// The most any pass of this configuration needs of the scratch, and the most words
    /// any step's tables hold ([`scratch`]).
    need_bound: Need,
    table_words_bound: usize,
    /// The table ring's one size ([`scratch::table_ring_bytes`]), reached at its first
    /// growth.
    ring_bytes: usize,
    /// The decode rungs' one table ([`scratch::rung_table_bytes`]): each step of a rung
    /// uploads its table there before its launches run, in stream order.
    rung_table: Option<Alloc>,
    had_rows: bool,
    /// Whether an eager step launches each pass as soon as its table is built, building
    /// the next pass's table while the device runs it ([`Self::set_overlap`]).
    overlap: bool,
    /// Whether the status word may hold the outcome of launches queued after the last
    /// read of it: a drafted step's tail, which the step leaves running. Nothing zeroes
    /// the word while it is set, and the next read of the word clears it.
    unread_status: bool,
    idle_scrubs: u64,
    records: Vec<Qwen4DraftRecord>,
    rungs: Vec<Rung>,
    path: DecodePath,
    stats: DecodeStats,
    misfits: u64,
    captures: u64,
    times: HostTimes,
    /// Whether the device's idle clock runs ([`Self::set_idle_clock`]).
    idle_clock: bool,
    /// Whether tables reach the table ring through its pinned mirror
    /// ([`Self::set_pinned_tables`]).
    pinned_tables: bool,
    /// The table ring's page-locked host mirror: a table is written at its part's offset
    /// and copied from there, so its copy is queued in stream order without the host
    /// waiting for the driver's staging buffers. A part is rewritten only after the ring
    /// wraps, which drains the device, so no copy still reads it. Zeroed by every scrub.
    ring_mirror: Option<HostAlloc>,
}

/// A decode rung: its rows and draft width, what it reserves and needs of the scratch
/// (its tables' width the current step's), and the programs its steps have run.
struct Rung {
    width: u32,
    rows: u32,
    caps: RungCaps,
    need: Need,
    progs: Vec<RungProg>,
}

/// A rung's program at one table width ([`Qwen4CudaExecutor::rung_width`]): that of the
/// first step at the width (every later step's must equal it but for its tables'
/// contents), its table's words and the graphs captured over it (one per run of launches
/// between the recording executor's read-backs), at the scratch's generation.
struct RungProg {
    tables: u32,
    ops: Vec<(Op, usize)>,
    words: usize,
    graphs: Vec<Box<dyn std::any::Any>>,
    generation: u64,
}

/// Every BF16 weight a linear reads, but the head.
fn linears(w: &DevWeights) -> Vec<&Bf16W> {
    fn mixer(m: &MixerW) -> [&Bf16W; 2] {
        [&m.down, &m.up]
    }
    fn layer(l: &LayerW) -> Vec<&Bf16W> {
        let mut v: Vec<&Bf16W> = Vec::new();
        if let Some(n) = &l.ngram {
            v.extend([&n.key, &n.value]);
        }
        v.extend(mixer(&l.attn_mixer));
        v.extend(match &l.block {
            BlockW::DeltaNet(d) => [&d.proj, &d.out],
            BlockW::Attention(a) => [&a.proj, &a.o],
        });
        v.extend(mixer(&l.mlp_mixer));
        v.extend([&l.moe.proj, &l.moe.shared_down]);
        v
    }
    let mut v: Vec<&Bf16W> = w.layers.iter().flat_map(layer).collect();
    v.extend(mixer(&w.final_mixer));
    if let Some(m) = &w.mtp {
        v.extend([&m.fc_embedding, &m.fc_hidden]);
        v.extend(layer(&m.layer));
        v.extend(mixer(&m.final_mixer));
    }
    v
}

/// In the fast profile, refuses a weight its GEMM form cannot read (the head on the f32
/// instance), and returns the f32 values a row of the widest split product takes.
fn check_fast(w: &DevWeights, splits: &[((u32, u32), u32)]) -> Result<usize> {
    let args = |b: &Bf16W| GemmArgs {
        m: 1,
        n: b.n,
        k: b.k,
        a: 0,
        b: 0,
        d: 0,
        sfa: 0,
        sfb: 0,
        alpha: 1.0,
    };
    bf16_form_in(splits, w.head.n, w.head.k, true).check(&args(&w.head))?;
    let mut width = 0;
    for b in linears(w) {
        let kind = bf16_kind_in(splits, b.n, b.k);
        kind.check(&args(b))
            .map_err(|e| CudaError::new(format!("a [{}, {}] weight on {kind:?}: {e}", b.n, b.k)))?;
        if let GemmKind::Bf16Split(s) = kind {
            width = width.max(s as usize * b.n as usize);
        }
    }
    Ok(width)
}

/// The model's dimensions as the kernels take them, from its configuration alone: the
/// stacked projections' widest rows ([`super::weights`]), and tables covering every group
/// of a `max_model_len` sequence. The executor refuses weights whose shapes differ.
/// Whether a model of `c` has the DeltaNet widths the chunked forward takes, so that its
/// executor can run chunked spans ([`Qwen4CudaExecutorConfig::span_hybrid`]).
pub fn chunked_widths(c: &Qwen4Config) -> bool {
    let d = &c.deltanet;
    (d.num_k_heads, d.num_v_heads, d.k_head_dim, d.v_head_dim)
        == (
            gdn_chunk::KEY_HEADS as usize,
            gdn_chunk::VALUE_HEADS as usize,
            KEY_DIM as usize,
            gdn_chunk::VALUE_DIM as usize,
        )
}

/// Refuses a chunk grid the executor cannot keep: [`Qwen4CudaExecutorConfig::span_hybrid`]
/// outside the fast profile, without the live state strategy, with a block size that does
/// not divide [`CHUNK`], or over DeltaNet widths the chunked forward does not take; and
/// [`Qwen4CudaExecutorConfig::dn_overlap`] without it.
fn check_hybrid(cfg: &Qwen4CudaExecutorConfig, d: &Dims, fast: bool) -> Result<()> {
    if cfg.dn_overlap && !cfg.span_hybrid {
        return Err(CudaError::new(
            "the recurrence's overlap is the chunked spans'",
        ));
    }
    if !cfg.span_hybrid {
        return Ok(());
    }
    if !fast {
        return Err(CudaError::new("chunked spans are the fast profile's"));
    }
    if cfg.strategy != StateStrategy::Live {
        return Err(CudaError::new("chunked spans need the live state strategy"));
    }
    if cfg.block_size == 0 || !CHUNK.is_multiple_of(cfg.block_size) {
        return Err(CudaError::new(format!(
            "chunked spans need a block size dividing {CHUNK}, not {}",
            cfg.block_size
        )));
    }
    let widths = (d.k_heads, d.v_heads, d.k_dim, d.v_dim);
    let want = (
        gdn_chunk::KEY_HEADS,
        gdn_chunk::VALUE_HEADS,
        KEY_DIM,
        gdn_chunk::VALUE_DIM,
    );
    if widths != want {
        return Err(CudaError::new(format!(
            "chunked spans need the DeltaNet's (key heads, value heads, key dim, value dim) \
             {want:?}, not {widths:?}"
        )));
    }
    Ok(())
}

fn dims_of(c: &Qwen4Config, cfg: &Qwen4CudaExecutorConfig) -> Result<Dims> {
    let (a, d, ix, m, ng) = (&c.attention, &c.deltanet, &c.indexer, &c.moe, &c.ngram);
    let dn_layers = c
        .layers
        .iter()
        .filter(|l| l.kind == LayerKind::DeltaNet)
        .count();
    let injections = c.layers.iter().filter(|l| l.ngram.is_some()).count();
    let bs = cfg.block_size;
    let proj = [
        // The DeltaNet's qkv, z, a and b.
        d.conv_dim() + d.value_dim() + 2 * d.num_v_heads,
        // The attention's q (with its gate), k, v and indexer keys.
        2 * a.num_q_heads * a.head_dim
            + 2 * a.num_kv_heads * a.head_dim
            + (ix.num_heads + 1) * ix.head_dim,
        // The router, the shared expert's gate and up, its scalar gate, to whole 8 rows.
        (m.num_experts + 2 * m.shared_intermediate + 1).next_multiple_of(8),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let proj = u32of(proj, "projection")?;
    Ok(Dims {
        hidden: u32of(c.hidden_size, "hidden")?,
        streams: u32of(c.streams, "streams")?,
        rank: u32of(c.mixer_rank, "mixer rank")?,
        vocab: u32of(c.vocab_size, "vocabulary")?,
        eps: c.rms_norm_eps,
        q_heads: u32of(a.num_q_heads, "query heads")?,
        kv_heads: u32of(a.num_kv_heads, "kv heads")?,
        head_dim: u32of(a.head_dim, "head dim")?,
        rotary: u32of(a.rotary_dim, "rotary")?,
        scale: a.softmax_scale,
        k_heads: u32of(d.num_k_heads, "key heads")?,
        v_heads: u32of(d.num_v_heads, "value heads")?,
        k_dim: u32of(d.k_head_dim, "key dim")?,
        v_dim: u32of(d.v_head_dim, "value dim")?,
        ix_heads: u32of(ix.num_heads, "index heads")?,
        ix_dim: u32of(ix.head_dim, "index dim")?,
        group: u32of(ix.group, "index group")?,
        budget: u32of(ix.budget_groups, "index budget")?,
        experts: u32of(m.num_experts, "experts")?,
        top_k: u32of(m.top_k, "top k")?,
        inter: u32of(m.intermediate, "expert width")?,
        shared: u32of(m.shared_intermediate, "shared expert width")?,
        norm_topk: m.norm_topk_prob,
        ngram_size: u32of(ng.ngram_size, "n-gram size")?,
        ng_heads_per: u32of(ng.heads_per_ngram, "n-gram heads")?,
        ng_head_dim: u32of(ng.head_dim(), "n-gram head dim")?,
        ng_width: u32of(ng.embed_dim, "n-gram width")?,
        ng_taps: u32of(ng.conv_kernel, "n-gram taps")?,
        ng_hist: u32of(ng.conv_history(), "n-gram history")?,
        reset_token: ng.reset_token,
        dn_layers,
        injections,
        groups: n32(cfg.max_model_len.div_ceil(bs) as usize) * bs / u32of(ix.group, "index group")?,
        proj,
    })
}

/// The BF16 linears' `(rows, columns)` from the configuration alone, in [`linears`]'
/// order (the MTP layer's when drafting).
fn linear_shapes(c: &Qwen4Config, drafting: bool) -> Vec<(u32, u32)> {
    let (a, d, ix, m) = (&c.attention, &c.deltanet, &c.indexer, &c.moe);
    let u = |x: usize| n32(x);
    let (h, sw, rank, streams) = (c.hidden_size, c.stream_width(), c.mixer_rank, c.streams);
    let mixer = |inject: bool| {
        [
            (u(rank + if inject { streams } else { 0 }), u(sw)),
            (u(sw), u(rank)),
        ]
    };
    let layer = |kind: LayerKind, ngram: bool| {
        let mut v = Vec::new();
        if ngram {
            v.extend([(u(sw), u(c.ngram.embed_dim)), (u(h), u(c.ngram.embed_dim))]);
        }
        v.extend(mixer(true));
        v.extend(match kind {
            LayerKind::DeltaNet => [
                (u(d.conv_dim() + d.value_dim() + 2 * d.num_v_heads), u(h)),
                (u(h), u(d.value_dim())),
            ],
            LayerKind::Attention => [
                (
                    u(2 * a.num_q_heads * a.head_dim
                        + 2 * a.num_kv_heads * a.head_dim
                        + (ix.num_heads + 1) * ix.head_dim),
                    u(h),
                ),
                (u(h), u(a.num_q_heads * a.head_dim)),
            ],
        });
        v.extend(mixer(true));
        v.extend([
            (
                u((m.num_experts + 2 * m.shared_intermediate + 1).next_multiple_of(8)),
                u(h),
            ),
            (u(h), u(m.shared_intermediate)),
        ]);
        v
    };
    let mut v: Vec<(u32, u32)> = c
        .layers
        .iter()
        .flat_map(|l| layer(l.kind, l.ngram.is_some()))
        .collect();
    v.extend(mixer(false));
    if drafting && c.mtp_layers > 0 {
        v.extend([(u(h), u(h)), (u(h), u(h))]);
        v.extend(layer(LayerKind::Attention, false));
        v.extend(mixer(false));
    }
    v
}

/// Each BF16 projection the fast profile runs, as its weight's shape `(n, k)` and its
/// GEMM form on the split shapes `splits` ([`bf16_form_in`]): the linears of
/// [`linear_shapes`] at BF16 rows, then the head at f32 rows.
pub fn fast_bf16_forms(
    c: &Qwen4Config,
    splits: &[((u32, u32), u32)],
    drafting: bool,
) -> Vec<((u32, u32), GemmKind)> {
    let head = (n32(c.vocab_size), n32(c.hidden_size));
    linear_shapes(c, drafting)
        .into_iter()
        .map(|(n, k)| ((n, k), bf16_form_in(splits, n, k, false)))
        .chain([(head, bf16_form_in(splits, head.0, head.1, true))])
        .collect()
}

/// f32 values a row of the widest split product takes among `shapes` on `splits`
/// ([`bf16_kind_in`]).
fn parts_width_of(shapes: &[(u32, u32)], splits: &[((u32, u32), u32)]) -> usize {
    shapes
        .iter()
        .filter_map(|&(n, k)| match bf16_kind_in(splits, n, k) {
            GemmKind::Bf16Split(s) => Some(s as usize * n as usize),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// What a rung of `rows` rows at draft width `w` reserves: a row's most folded
/// positions (the drafts a live image runs behind, or the whole tail), its most state
/// writes, a tap and a kept stream, one closing group per drafter row, every list's
/// most positions, and a sequence's tables a row.
fn rung_caps_of(
    d: &Dims,
    cfg: &Qwen4CudaExecutorConfig,
    fast: bool,
    rows: u32,
    w: u32,
) -> Result<RungCaps> {
    let (r, wu) = (rows as usize, w as usize);
    let bs = cfg.block_size as usize;
    let hn = d.ng_hist as usize;
    let fold = match cfg.strategy {
        StateStrategy::Live => cfg.draft_tokens as usize,
        StateStrategy::Lagging => (cfg.block_size - 1 + cfg.draft_tokens) as usize,
    };
    let writes = ((fold + 1) / bs + 1).min(crate::deltanet::SEQ_WRITES);
    let cap = d.list_cap();
    let list = |rows: u32, page_size: u32| -> Result<ListCaps> {
        let fa2 = if fast {
            Some(PassCaps::with_split_keys(
                Reduction::Split,
                rows,
                1,
                d.q_heads / d.kv_heads,
                page_size,
                cap.div_ceil(page_size),
                cap,
                crate::fa2_d256::MAX_TILE,
                crate::fa2_d256::LIST_SPLIT_KEYS,
            )?)
        } else {
            None
        };
        Ok(ListCaps {
            width: d.table_width(),
            seqs: r,
            fa2,
        })
    };
    let g = d.group;
    Ok(RungCaps {
        a: TargetCaps {
            staged: r * (fold + 1 + wu),
            stage_conv: r * (3 + fold + 1 + wu),
            stage_ab: r * (fold + 1 + wu),
            post_conv: r * (3 * writes + 3 + 1 + wu),
            post_ab: r * (1 + wu),
            ng_stage: r * (hn + fold),
            ng_post: r * (hn * writes + hn + 1 + wu),
            list: list(rows * (1 + w), g)?,
        },
        lead: DrafterCaps {
            close: r,
            list: list(rows, 1)?,
        },
        chain: DrafterCaps {
            close: r,
            list: list(rows, 1)?,
        },
        keep: 2 * r,
    })
}

/// What a rung's steps need of the scratch, whatever their rows: at least what
/// [`Qwen4CudaExecutor::build_and_run`] asks for any step the rung's caps take.
fn rung_need_of(d: &Dims, cfg: &Qwen4CudaExecutorConfig, rows: u32, w: u32, c: &RungCaps) -> Need {
    let (r, wu) = (rows as usize, w as usize);
    let drafting = cfg.draft_tokens > 0;
    Need {
        rows: r * (1 + wu),
        staged: c.a.staged,
        conv_rows: c.a.stage_conv,
        // Each row's history, then its staged positions.
        ng_rows: c.a.staged + r * d.ng_hist as usize,
        head: r * (1 + wu),
        close: if drafting { r } else { 0 },
        samples: r * (1 + wu),
        drafting: if wu > 0 { r } else { 0 },
        pad: c.pad(d.group as usize),
    }
}

fn ex(e: CudaError) -> ExecutorError {
    ExecutorError(e.to_string())
}

/// A count the configuration bounds far below 2^32 (rows, layers, drafts).
fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a count within the kernels' 32-bit range")
}

fn u32of(x: usize, what: &str) -> Result<u32> {
    narrow(x, what)
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    /// An executor over `model` on `dev`. Refuses a configuration the kernels cannot run.
    pub fn new(dev: D, model: &Qwen4Model, cfg: Qwen4CudaExecutorConfig) -> Result<Self> {
        let c = model.config();
        let (a, d, ix, m, ng) = (&c.attention, &c.deltanet, &c.indexer, &c.moe, &c.ngram);
        if d.k_head_dim != KEY_DIM as usize || d.v_head_dim > 128 || d.conv_kernel != 4 {
            return Err(CudaError::new(
                "the DeltaNet kernels take key dim 128, value dim at most 128, conv width 4",
            ));
        }
        if a.head_dim > 256 || a.head_dim > ROPE_MAX as usize || a.rotary_dim > a.head_dim {
            return Err(CudaError::new("attention head dim past the kernels'"));
        }
        if !c.hidden_size.is_multiple_of(128)
            || !m.intermediate.is_multiple_of(128)
            || c.hidden_size > HIDDEN_MAX as usize
            || c.stream_width() > NORM_MAX as usize
        {
            return Err(CudaError::new(
                "widths must be whole 128-blocks within the kernels' staged widths",
            ));
        }
        if ng.conv_kernel > TAPS_MAX as usize || ng.conv_kernel < 2 {
            return Err(CudaError::new(
                "the n-gram convolution's taps past the kernels'",
            ));
        }
        if !ix.head_dim.is_multiple_of(2) {
            return Err(CudaError::new(
                "indexer head dim must be even for word-sized copies and encryption",
            ));
        }
        if cfg.block_size == 0 || !(cfg.block_size as usize).is_multiple_of(ix.group) {
            return Err(CudaError::new(
                "the block size must be a positive multiple of the indexer's group",
            ));
        }
        let kinds: Vec<LayerKind> = c.layers.iter().map(|l| l.kind).collect();
        let dn_layers = kinds.iter().filter(|&&l| l == LayerKind::DeltaNet).count();
        let attn_layers = kinds.len() - dn_layers;
        let injections = c.layers.iter().filter(|l| l.ngram.is_some()).count();
        if dn_layers == 0 || attn_layers == 0 {
            return Err(CudaError::new(
                "the executor runs a model with both layer kinds",
            ));
        }
        let k = cfg.draft_tokens;
        let drafting = k > 0;
        let rope_positions = cfg.max_model_len + k + 1;
        let weights = DevWeights::load(&dev, model, drafting, rope_positions)?;
        let mut proj = 0u32;
        let mut layers: Vec<&super::weights::LayerW> = weights.layers.iter().collect();
        if let Some(mtp) = &weights.mtp {
            layers.push(&mtp.layer);
        }
        for l in &layers {
            proj = proj.max(l.moe.proj.n).max(match &l.block {
                BlockW::DeltaNet(w) => w.proj.n,
                BlockW::Attention(w) => w.proj.n,
            });
        }
        let bs = cfg.block_size;
        let dims = dims_of(c, &cfg)?;
        if proj != dims.proj {
            return Err(CudaError::new(format!(
                "the widest stacked projection has {proj} rows, not the configuration's {}",
                dims.proj
            )));
        }
        let shapes: Vec<(u32, u32)> = linears(&weights).iter().map(|b| (b.n, b.k)).collect();
        if shapes != linear_shapes(c, drafting) {
            return Err(CudaError::new(
                "the BF16 linears' shapes differ from the configuration's",
            ));
        }
        let w = dims.kv_width() as usize;
        let g = dims.group as usize;
        // The indexer keys of a block: per page of `group` positions and per layer, its
        // raw keys and its compressed key.
        let x_bytes = |layers: usize| bs as usize / g * layers * (g + 1) * ix.head_dim * 2;
        let mut pools = Vec::new();
        let groups = if drafting { 2 } else { 1 };
        for gi in 0..groups {
            let layers = if gi == TARGET { attn_layers } else { 1 };
            let block_bytes = layers * 2 * bs as usize * w * 2;
            // Every block the seam names, then the pad blocks.
            let blocks = (cfg.num_blocks + pad_blocks(bs, k)) as usize;
            let data = Alloc::new(&dev, blocks * block_bytes)?;
            let mut planes = vec![Plane::new(&dev, blocks, x_bytes(layers))?];
            if gi == DRAFTER {
                planes.push(Plane::new(&dev, blocks, dims.sw() as usize * 2)?);
            }
            pools.push(KvPool {
                data,
                block_bytes,
                planes,
                layers: u32of(layers, "layers")?,
            });
        }
        let data_bytes = dims.data_bytes();
        // Images a whole number of conv rows and of n-gram rows apart (and of 256 bytes),
        // so the row copies address any image's histories as rows of one buffer.
        let conv_row = dims.conv_dim() as usize * 4;
        let ng_row = dims.sw() as usize * 4;
        let image_stride = (data_bytes + 4).next_multiple_of(lcm(lcm(256, conv_row), ng_row));
        let pools = Pools::new(
            &dev,
            pools,
            PoolCounts {
                num_blocks: cfg.num_blocks,
                host_blocks: cfg.host_blocks,
                state_buffers: cfg.state_buffers,
                host_state_buffers: cfg.host_state_buffers,
            },
            data_bytes,
            image_stride,
        )?;
        let slots_n = cfg.num_state_slots as usize;
        // Every slot the seam names, then the pad slot.
        let live = Alloc::new(&dev, (slots_n + 1) * image_stride)?;
        let tail_cap = bs - 1 + k;
        let ring = (slots_n + 1) * tail_cap.max(1) as usize;
        let tails_conv = Alloc::new(&dev, dn_layers * ring * conv_row)?;
        let tails_ab = Alloc::new(&dev, dn_layers * ring * 2 * dims.v_heads as usize * 4)?;
        let tails_ng = Alloc::new(&dev, injections.max(1) * ring * ng_row)?;
        let hiddens = Alloc::new(
            &dev,
            (slots_n + 1) * (k as usize + 1) * dims.sw() as usize * 2,
        )?;
        let done = Alloc::new(&dev, 4)?;
        let group = |name: &str, role, layers: usize| KvGroupSpec {
            name: name.into(),
            role,
            attention: AttentionKind::Full,
            num_layers: n32(layers),
            num_kv_heads: dims.kv_heads,
            head_dim_qk: dims.head_dim,
            head_dim_v: dims.head_dim,
            num_blocks: cfg.num_blocks,
            host_blocks: cfg.host_blocks,
            ratio: 1,
            device: 0,
            coverage: Coverage::All,
        };
        let mut kv_groups = vec![group("attention", KvRole::Target, attn_layers)];
        if drafting {
            kv_groups.push(group("mtp", KvRole::Drafter, 1));
        }
        let dn_bytes = dims.ngram_offset();
        let mut state_groups = vec![StateGroupSpec {
            name: "deltanet".into(),
            num_layers: u32of(dn_layers, "layers")?,
            device: 0,
            image_bytes: (dn_bytes + 4) as u64,
        }];
        if injections > 0 {
            state_groups.push(StateGroupSpec {
                name: "ngram".into(),
                num_layers: u32of(injections, "injections")?,
                device: 0,
                image_bytes: (data_bytes - dn_bytes) as u64,
            });
        }
        let spec = ModelSpec {
            vocab_size: dims.vocab,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: bs,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: k,
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: if injections > 0 {
                u32of(ng.context(), "token history")?
            } else {
                0
            },
            state: Some(StateSpec {
                groups: state_groups,
                num_buffers: cfg.state_buffers,
                host_buffers: cfg.host_state_buffers,
                tail_positions: tail_cap,
            }),
        };
        spec.validate()
            .map_err(|e| CudaError::new(format!("spec: {e:?}")))?;
        let width = spec.max_blocks_per_seq() as usize;
        debug_assert_eq!(dims.groups, n32(width) * bs / dims.group);
        let scratch = Scratch::new(&dev)?;
        let fast = dev.profile() == QwenProfile::Fast;
        let parts_width = if fast {
            check_fast(&weights, &cfg.bf16_splits)?
        } else {
            0
        };
        debug_assert_eq!(
            parts_width,
            if fast {
                parts_width_of(&shapes, &cfg.bf16_splits)
            } else {
                0
            }
        );
        check_hybrid(&cfg, &dims, fast)?;
        let need_bound = scratch::need_bound(&dims, &cfg, fast)?;
        let table_words_bound = scratch::step_table_words(&dims, &cfg, &need_bound);
        let ring_bytes = scratch::table_ring_bytes(table_words_bound);
        Ok(Self {
            fast,
            parts_width,
            need_bound,
            table_words_bound,
            ring_bytes,
            rung_table: None,
            tables: vec![vec![vec![NULL_BLOCK; width]; groups]; slots_n],
            seat_tables: seats::SeatTables::new(&dev, &dims, &cfg)?,
            slots: vec![SlotRec::default(); slots_n],
            dev,
            dims,
            weights,
            pools,
            live,
            tails_conv,
            tails_ab,
            tails_ng,
            tail_cap,
            hiddens,
            done,
            spec,
            cfg,
            steps: 0,
            scratch,
            had_rows: false,
            overlap: true,
            unread_status: false,
            idle_scrubs: 0,
            records: Vec::new(),
            rungs: Vec::new(),
            path: DecodePath::Eager,
            stats: DecodeStats::default(),
            misfits: 0,
            captures: 0,
            times: HostTimes::default(),
            idle_clock: false,
            pinned_tables: true,
            ring_mirror: None,
        })
        .and_then(|mut ex: Self| {
            ex.init_seat_tables()?;
            ex.rungs = ex.ladder()?;
            if ex.cfg.graphs == CudaGraphs::On {
                ex.set_decode_path(DecodePath::Replay)?;
            }
            Ok(ex)
        })
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    pub fn config(&self) -> &Qwen4CudaExecutorConfig {
        &self.cfg
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Rows recorded since the last call.
    pub fn take_records(&mut self) -> Vec<Qwen4DraftRecord> {
        std::mem::take(&mut self.records)
    }

    /// Bytes of the weights on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weights.bytes
    }

    fn state_addr(&self, b: u32) -> u64 {
        self.pools.state_addr(b)
    }

    fn live_addr(&self, slot: Slot) -> u64 {
        self.live.addr + u64::from(slot) * self.pools.image_stride as u64
    }

    /// Slots with per-slot memory: every slot the seam names, then the pad slot.
    fn slot_count(&self) -> usize {
        self.cfg.num_state_slots as usize + 1
    }

    /// The padding rows' slot: past every slot the seam names. Its logical block `j` is
    /// pad block `j` ([`Self::pad_block`]).
    pub(super) fn pad_slot(&self) -> Slot {
        self.cfg.num_state_slots
    }

    /// Pad block `j` of each KV pool: past every block the seam names, so no table,
    /// maintenance or transfer reaches it.
    pub(super) fn pad_block(&self, j: u32) -> u32 {
        assert!(
            j < pad_blocks(self.cfg.block_size, self.cfg.draft_tokens),
            "a padding row past its pad blocks"
        );
        self.cfg.num_blocks + j
    }

    /// What padding leaves data in besides the scratch: the pad block of each pool and
    /// the pad slot's live image, tail and kept streams.
    fn pad_ranges(&self) -> Vec<(u64, usize)> {
        let n = pad_blocks(self.cfg.block_size, self.cfg.draft_tokens);
        let mut r: Vec<(u64, usize)> = (0..n)
            .flat_map(|j| {
                let b = self.pad_block(j);
                self.pools.kv.iter().flat_map(move |p| p.ranges(b))
            })
            .collect();
        let ps = self.pad_slot();
        r.push((self.live_addr(ps), self.pools.image_stride));
        r.extend(self.tail_ranges(ps));
        r.push(self.hidden_range(ps));
        r
    }

    /// Rows of one tail layer: every slot's ring.
    fn tail_layer_rows(&self) -> usize {
        self.slot_count() * self.tail_ring() as usize
    }

    /// Rows of a slot's tail ring: its capacity, at least one.
    fn tail_ring(&self) -> u32 {
        self.tail_cap.max(1)
    }

    fn tail_index(&self, slot: Slot, pos: u32) -> u32 {
        slot * self.tail_ring() + pos % self.tail_ring()
    }

    /// A slot's tail rows of every layer and injection.
    fn tail_ranges(&self, slot: Slot) -> Vec<(u64, usize)> {
        let cap = self.tail_ring() as usize;
        let layer_rows = self.tail_layer_rows();
        let mut r = Vec::new();
        for (arr, row, n) in [
            (
                &self.tails_conv,
                self.dims.conv_dim() as usize * 4,
                self.dims.dn_layers,
            ),
            (
                &self.tails_ab,
                2 * self.dims.v_heads as usize * 4,
                self.dims.dn_layers,
            ),
            (
                &self.tails_ng,
                self.dims.sw() as usize * 4,
                self.dims.injections,
            ),
        ] {
            for l in 0..n {
                let at = (l * layer_rows + slot as usize * cap) * row;
                r.push((arr.addr + at as u64, cap * row));
            }
        }
        r
    }

    fn hidden_range(&self, slot: Slot) -> (u64, usize) {
        let row = (self.cfg.draft_tokens as usize + 1) * self.dims.sw() as usize * 2;
        (self.hiddens.addr + (slot as usize * row) as u64, row)
    }

    fn block_of(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        if slot == self.pad_slot() {
            return self.pad_block(pos / self.cfg.block_size);
        }
        let b = self.tables[slot as usize][group][(pos / self.cfg.block_size) as usize];
        assert_ne!(
            b, NULL_BLOCK,
            "slot {slot} group {group} position {pos}: unmapped block"
        );
        b
    }

    /// A block this slot may write: mapped by no other slot.
    fn writable_block(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        if slot == self.pad_slot() {
            return self.pad_block(pos / self.cfg.block_size);
        }
        let b = self.block_of(slot, group, pos);
        let idx = (pos / self.cfg.block_size) as usize;
        let shared = self
            .tables
            .iter()
            .enumerate()
            .any(|(s, t)| s != slot as usize && t[group][idx] == b);
        assert!(
            !shared,
            "slot {slot} group {group} position {pos}: write to a shared block"
        );
        assert!(
            !self.pools.is_encrypted(n32(group), b),
            "slot {slot}: write to an encrypted block"
        );
        b
    }

    /// The source a slot's recurrences start from for positions up to `upto`.
    fn source(&self, slot: Slot, upto: u32, writes_after: u32) -> (Src, u32) {
        source(
            self.cfg.strategy,
            &self.pools,
            slot,
            &self.slots[slot as usize],
            upto,
            writes_after,
        )
    }

    /// The target's streams at `pos` for `slot`: what its last row kept, or the tap of
    /// the drafter block ending there (after a resume).
    fn hidden_before(&self, slot: Slot, pos: u32) -> (u32, u32) {
        let k1 = self.cfg.draft_tokens + 1;
        if let Some(i) = self.slots[slot as usize]
            .hiddens
            .iter()
            .position(|&q| q == pos)
        {
            return (buf::H_KEPT, slot * k1 + n32(i));
        }
        (buf::H_TAPS, self.block_of(slot, DRAFTER, pos))
    }
}

// ---- memory and maintenance ----

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    fn reset_slot(&mut self, slot: Slot) -> Result<()> {
        let s = slot as usize;
        self.reset_seat(slot)?;
        for g in &mut self.tables[s] {
            g.fill(NULL_BLOCK);
        }
        self.slots[s] = SlotRec::default();
        let (h, hn) = self.hidden_range(slot);
        // SAFETY: the slot's own ranges of the live images, tails and kept streams.
        unsafe {
            self.dev
                .zero(self.live_addr(slot), self.pools.image_stride)?;
            for (a, n) in self.tail_ranges(slot) {
                self.dev.zero(a, n)?;
            }
            self.dev.zero(h, hn)?;
        }
        Ok(())
    }

    fn set_tag(&mut self, b: u32, len: u32) -> Result<()> {
        self.pools.set_tag(&self.dev, b, len)
    }

    /// The state at `len` for `slot` into `buffer`: the slot's source folded over its
    /// tail, no tokens run.
    fn save_state(&mut self, slot: Slot, len: u32, buffer: u32) -> Result<()> {
        let (base, _) = self.slots[slot as usize]
            .base
            .expect("a state saved from a slot that holds none");
        assert!(
            len.is_multiple_of(self.cfg.block_size),
            "a state saved off a boundary"
        );
        assert!(
            buffer == base || self.pools.state_is_free(buffer),
            "state buffer {buffer}: saved into while it holds a state"
        );
        self.flush_seat_tables()?;
        let (src, src_pos) = self.source(slot, len, len + 1);
        let run = Run {
            slot,
            start: len,
            host: Vec::new(),
            contexts: Vec::new(),
            src,
            src_pos,
            writes: vec![(len, buffer)],
            live_store: false,
            drafts: 0,
            tail_from: u32::MAX,
            kv: false,
            chunked: false,
        };
        self.had_rows = true;
        let runs = [run];
        self.reserve(&self.need_of(&runs, 0, 0, 0))?;
        self.zero_status()?;
        let (at, words) = self.target_at(&runs, None)?;
        let was = self.enter(Stage::Launch);
        let tb = self.upload_table(&words)?;
        self.fold_program(&at, tb)?;
        self.enter(was);
        self.check_status("state save")?;
        self.set_tag(buffer, len)
    }

    fn maintain(&mut self, step: &StepInput) -> Result<()> {
        crate::pools::maintain(self, step)
    }
}

impl<D: Qwen4Device> Maintained for Qwen4CudaExecutor<D> {
    type Dev = D;

    fn parts(&mut self) -> (&D, &mut Pools) {
        (&self.dev, &mut self.pools)
    }

    fn save_state(&mut self, slot: Slot, len: u32, buffer: u32) -> Result<()> {
        Qwen4CudaExecutor::save_state(self, slot, len, buffer)
    }

    fn reset_slot(&mut self, slot: Slot) -> Result<()> {
        Qwen4CudaExecutor::reset_slot(self, slot)
    }
}

// ---- the step ----

/// One row of a step.
#[derive(Clone, Debug)]
struct Row {
    slot: Slot,
    c: u32,
    toks: Vec<u32>,
    k: u32,
    sample: bool,
    params: SamplingParams,
    /// The n-gram context before the row's first token.
    context: Vec<u32>,
    run: Run,
    /// The new base `(buffer, len)` after the row's writes.
    new_base: (u32, u32),
    /// The drafter's streams input for its row at `c`: a kept row or a tap.
    hidden_before: Option<(u32, u32)>,
}

impl Row {
    fn p(&self) -> u32 {
        self.c + n32(self.toks.len()) - 1
    }
    fn e(&self) -> u32 {
        self.p() + 1
    }
}

/// Per token of `toks` from `ctx`, its context, flattened.
fn contexts_of(ctx: &[u32], toks: &[u32]) -> Vec<u32> {
    let mut c = ctx.to_vec();
    let mut out = Vec::with_capacity(toks.len() * c.len());
    for &t in toks {
        out.extend_from_slice(&c);
        advance_context(&mut c, t);
    }
    out
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    fn row_of(&self, step: &StepInput, i: usize, e: &SeqEntry, writes: Vec<StateWrite>) -> Row {
        assert!(e.num_tokens >= 1, "a row needs at least one host token");
        let start = e.token_start as usize;
        let end = start + e.num_tokens as usize;
        for (j, &pos) in step.positions[start..end].iter().enumerate() {
            assert_eq!(
                pos,
                e.context_len + n32(j),
                "positions disagree with context_len"
            );
        }
        let p = e.context_len + e.num_tokens - 1;
        let k = if e.sample { e.num_drafts } else { 0 };
        assert!(
            k <= self.cfg.draft_tokens,
            "{k} drafts requested; the executor drafts {}",
            self.cfg.draft_tokens
        );
        assert!(
            p > 0 || k == 0,
            "slot {}: {k} drafts requested at position 0",
            e.slot
        );
        let h = self.spec.token_history as usize;
        let context: Vec<u32> = step.aux.history_ids[i * h..(i + 1) * h]
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                if (e.context_len as usize + j) < h {
                    self.dims.reset_token
                } else {
                    t
                }
            })
            .collect();
        let base = step.aux.state_rows[i];
        let toks = step.token_ids[start..end].to_vec();
        Row {
            slot: e.slot,
            c: e.context_len,
            k,
            sample: e.sample,
            params: e.sampling,
            run: Run {
                slot: e.slot,
                start: e.context_len,
                host: toks.clone(),
                contexts: contexts_of(&context, &toks),
                src: Src::Zero,
                src_pos: 0,
                writes: writes.iter().map(|w| (w.len, w.buffer)).collect(),
                live_store: true,
                drafts: 0,
                tail_from: 0,
                kv: true,
                chunked: step.aux.chunked.get(i).copied().unwrap_or(false),
            },
            context,
            toks,
            new_base: writes
                .last()
                .map_or((base.base, base.base_len), |w| (w.buffer, w.len)),
            hidden_before: None,
        }
    }

    /// Checks a row's base and writes as the reference executor does, starts a fresh
    /// slot at its base, and fixes the row's source and drafter input.
    fn check_row(&mut self, row: &mut Row, base: StateRow) {
        let slot = row.slot;
        let bs = self.cfg.block_size;
        let StateRow { base, base_len } = base;
        let rec = &mut self.slots[slot as usize];
        match rec.base {
            Some(b) => assert_eq!(
                b,
                (base, base_len),
                "slot {slot}: the row's base is not the slot's"
            ),
            None => {
                assert_eq!(
                    row.c, base_len,
                    "slot {slot}: a fresh slot starts at its base"
                );
                rec.base = Some((base, base_len));
                rec.tail_len = 0;
                rec.live_pos = None;
            }
        }
        assert!(
            base_len.is_multiple_of(bs) && base_len <= row.c,
            "slot {slot}: base off a boundary"
        );
        let writes = &row.run.writes;
        for (i, &(len, buffer)) in writes.iter().enumerate() {
            assert!(
                len > base_len && len <= row.e() && len.is_multiple_of(bs),
                "slot {slot}: a state write at {len} outside ({base_len}, {}]",
                row.e()
            );
            assert!(i == 0 || writes[i - 1].0 < len, "state writes out of order");
            assert!(
                buffer != NULL_STATE && buffer < self.cfg.state_buffers,
                "a state write into buffer {buffer}"
            );
            if buffer == base {
                assert_eq!(
                    i + 1,
                    writes.len(),
                    "slot {slot}: its base overwritten early"
                );
            } else {
                assert!(
                    self.pools.state_is_free(buffer),
                    "state buffer {buffer}: written while it holds a state"
                );
            }
        }
        let first_write = writes.first().map_or(u32::MAX, |w| w.0);
        let (src, src_pos) = self.source(slot, row.c, first_write);
        row.run.src = src;
        row.run.src_pos = src_pos;
        row.run.tail_from = row.new_base.1;
        if row.run.chunked {
            assert!(
                row.c.is_multiple_of(CHUNK) && src_pos == row.c && row.k == 0,
                "slot {slot}: a chunked row at {} from {src_pos} with {} drafts",
                row.c,
                row.k
            );
            let e = row.e();
            assert!(
                row.run
                    .writes
                    .iter()
                    .all(|&(len, _)| len == e || len.is_multiple_of(CHUNK)),
                "slot {slot}: a chunked row's state write off the grid"
            );
        }
        if self.cfg.draft_tokens > 0 && row.c >= 1 {
            row.hidden_before = Some(self.hidden_before(slot, row.c - 1));
        }
    }

    /// Zeroes the status word before the launches whose outcome a read of it reports,
    /// unless it may hold a tail's unread outcome ([`Self::unread_status`]): that word is
    /// zero but for the tail's errors, and the next read reports both.
    fn zero_status(&self) -> Result<()> {
        if self.unread_status {
            return Ok(());
        }
        // SAFETY: the read-back's status word.
        unsafe { self.dev.zero(self.status_addr(), 4) }
    }

    /// Reads the status word after everything queued, `what` naming the launches it
    /// reports (and a pending tail's).
    fn check_status(&mut self, what: &str) -> Result<()> {
        let s = self.read_u32s(self.status_addr(), 1)?[0];
        self.status_read(s, what)
    }

    /// The status word's value `s`, read after everything queued: an error unless zero.
    fn status_read(&mut self, s: u32, what: &str) -> Result<()> {
        let tail = std::mem::take(&mut self.unread_status);
        if s != 0 {
            let also = if tail {
                " (or the last step's tail)"
            } else {
                ""
            };
            return Err(CudaError::new(format!("{what}{also} status {s:#x}")));
        }
        Ok(())
    }

    /// Reads a tail's outcome, if one is unread, before anything that zeroes or moves the
    /// status word.
    pub(super) fn settle_status(&mut self) -> Result<()> {
        if self.unread_status {
            self.check_status("the last step's tail")?;
        }
        Ok(())
    }

    /// Where launches report their errors (the read-back's first word): for tests that
    /// raise one.
    pub fn status_word(&self) -> u64 {
        self.status_addr()
    }

    /// Whether the status word may hold the unread outcome of a step's tail.
    pub fn status_unread(&self) -> bool {
        self.unread_status
    }

    /// Whether an eager step launches each pass as soon as its table is built (the
    /// default), or builds every table before its first launch. The device runs the same
    /// launches over the same tables either way.
    pub fn set_overlap(&mut self, on: bool) {
        self.overlap = on;
    }

    /// Starts or stops the device's idle clock
    /// ([`crate::memory::DeviceMemory::idle_from`]), dropping what it timed: while on,
    /// each step's host stages that queue nothing (and the time between steps) open idle
    /// intervals, so [`Self::idle_times`] is the device's time waiting on the host, by
    /// stage ([`super::host_times::idle_kind_name`]). A few events a stage; no launch,
    /// copy or output depends on it.
    pub fn set_idle_clock(&mut self, on: bool) -> Result<()> {
        self.dev.set_idle_clock(on)?;
        self.idle_clock = on;
        Ok(())
    }

    /// What the idle clock has timed.
    pub fn idle_times(&self) -> IdleTimes {
        self.dev.idle_times()
    }

    /// Whether tables reach the table ring through its pinned host mirror (on by
    /// default), or are copied from pageable memory as they are built.
    pub fn set_pinned_tables(&mut self, on: bool) {
        self.pinned_tables = on;
    }

    /// Enters stage `s` of the step, returning the stage it left; with the idle clock on,
    /// a stage that queues nothing opens an idle interval of its kind, and one that
    /// queues work closes it.
    pub(super) fn enter(&mut self, s: Stage) -> Stage {
        let was = self.times.enter(s);
        if self.idle_clock {
            match s {
                Stage::Upload | Stage::Launch | Stage::Readback => self.dev.idle_to(),
                _ => self.dev.idle_from(s as usize),
            }
        }
        was
    }

    fn begin_step(&mut self) {
        self.times.start();
        if self.idle_clock {
            self.dev.idle_from(Stage::Maintain as usize);
        }
    }

    fn end_step(&mut self, rows: usize) {
        self.times.finish(rows);
        if self.idle_clock {
            self.dev.idle_from(IDLE_BETWEEN);
        }
    }

    fn step(&mut self, step: &StepInput) -> Result<StepOutput> {
        self.begin_step();
        self.maintain(step)?;
        self.enter(Stage::Rows);
        for u in &step.table_updates {
            assert!(
                (u.group as usize) < self.pools.kv.len(),
                "a table update names group {}",
                u.group
            );
            self.tables[u.slot as usize][u.group as usize][u.index as usize] = u.block;
            self.seat_tables.mark(u.slot, u.group as usize, u.index);
        }
        self.flush_seat_tables()?;
        assert_eq!(
            step.aux.state_rows.len(),
            step.seqs.len(),
            "every row names its state base"
        );
        assert_eq!(
            step.aux.history_ids.len(),
            step.seqs.len() * self.spec.token_history as usize,
            "every row carries its token history"
        );
        assert!(
            step.aux.chunked.is_empty() || step.aux.chunked.len() == step.seqs.len(),
            "chunked rows marked for some rows"
        );
        assert!(
            self.cfg.span_hybrid || !step.aux.chunked.contains(&true),
            "a chunked row without a chunk grid"
        );
        let mut by_row: HashMap<u32, Vec<StateWrite>> = HashMap::new();
        let mut written = HashSet::new();
        for w in &step.aux.state_writes {
            assert!(
                written.insert(w.buffer),
                "state buffer {} written twice",
                w.buffer
            );
            by_row.entry(w.row).or_default().push(*w);
        }
        for (i, r) in step.aux.state_rows.iter().enumerate() {
            if r.base != NULL_STATE {
                let foreign = step
                    .aux
                    .state_writes
                    .iter()
                    .any(|w| w.buffer == r.base && w.row as usize != i);
                assert!(
                    !foreign,
                    "state buffer {}: written while another row reads it",
                    r.base
                );
            }
        }
        let mut rows: Vec<Row> = Vec::with_capacity(step.seqs.len());
        for (i, e) in step.seqs.iter().enumerate() {
            rows.push(self.row_of(step, i, e, by_row.remove(&n32(i)).unwrap_or_default()));
        }
        for (i, row) in rows.iter_mut().enumerate() {
            self.check_row(row, step.aux.state_rows[i]);
        }
        let stride = self.spec.max_draft_tokens + 1;
        if rows.is_empty() {
            self.enter(Stage::Post);
            if std::mem::take(&mut self.had_rows) {
                self.idle_scrub()?;
            }
            self.end_step(0);
            return Ok(StepOutput {
                tokens: Vec::new(),
                stride,
                num_tokens: Vec::new(),
                logits: step.return_logits.then(Vec::new),
            });
        }
        self.had_rows = true;
        let target_rows: usize = rows.iter().map(|r| r.toks.len() + r.k as usize).sum();
        let produced = self.run_rows(&rows)?;

        let mut out = StepOutput {
            tokens: vec![0; rows.len() * stride as usize],
            stride,
            num_tokens: vec![0; rows.len()],
            logits: step.return_logits.then(Vec::new),
        };
        let vocab = self.dims.vocab as usize;
        for (i, (toks, logit_rows)) in produced.iter().enumerate() {
            let base = i * stride as usize;
            out.tokens[base..base + toks.len()].copy_from_slice(toks);
            out.num_tokens[i] = n32(toks.len());
            if let Some(l) = out.logits.as_mut() {
                self.enter(Stage::Readback);
                let mut v = Vec::new();
                for &lr in logit_rows {
                    let at = self.s(B::Lt) + (lr as usize * vocab * 4) as u64;
                    let w = self.read_u32s(at, vocab)?;
                    v.push(w.into_iter().map(f32::from_bits).collect());
                }
                l.push(v);
                self.enter(Stage::Post);
            }
        }
        for r in &rows {
            for &(len, b) in &r.run.writes {
                self.set_tag(b, len)?;
            }
        }
        let drafting = self.cfg.draft_tokens > 0;
        for r in &rows {
            let (nb, nl) = r.new_base;
            let rec = &mut self.slots[r.slot as usize];
            rec.base = Some((nb, nl));
            rec.tail_len = r.e() + r.k - nl;
            assert!(
                rec.tail_len <= self.tail_cap,
                "slot {}: a tail past its capacity",
                r.slot
            );
            rec.live_pos = (self.cfg.strategy == StateStrategy::Live).then_some(r.e());
            if drafting {
                rec.hiddens = (r.p()..=r.p() + r.k).collect();
            }
        }
        self.end_step(target_rows);
        Ok(out)
    }

    /// A padding row of a rung of draft width `w`: the pad token at position `K` of the
    /// pad slot, from the zero state, keeping nothing.
    fn pad_row(&self, w: u32) -> Row {
        let k = self.cfg.draft_tokens;
        let slot = self.pad_slot();
        let context = vec![PAD_TOKEN; self.spec.token_history as usize];
        Row {
            slot,
            c: k,
            toks: vec![PAD_TOKEN],
            k: w,
            sample: true,
            params: SamplingParams::greedy(),
            run: Run {
                slot,
                start: k,
                host: vec![PAD_TOKEN],
                contexts: contexts_of(&context, &[PAD_TOKEN]),
                src: Src::Zero,
                src_pos: k,
                writes: Vec::new(),
                live_store: false,
                drafts: 0,
                tail_from: u32::MAX,
                kv: true,
                chunked: false,
            },
            context,
            new_base: (NULL_STATE, u32::MAX),
            hidden_before: (k > 0).then_some((buf::H_KEPT, slot * (k + 1))),
        }
    }

    /// The rungs: every row count of each width's ladder.
    fn ladder(&self) -> Result<Vec<Rung>> {
        let k = self.cfg.draft_tokens;
        let mut rungs = Vec::new();
        for (w, rows) in crate::mimo::draft::draft_ladders(&self.cfg.buckets, k) {
            for r in rows {
                let caps = self.rung_caps(r, w)?;
                rungs.push(Rung {
                    width: w,
                    rows: r,
                    caps,
                    need: self.rung_need(r, w, &caps),
                    progs: Vec::new(),
                });
            }
        }
        Ok(rungs)
    }

    /// What a rung of `rows` rows at draft width `w` reserves ([`rung_caps_of`]).
    fn rung_caps(&self, rows: u32, w: u32) -> Result<RungCaps> {
        rung_caps_of(&self.dims, &self.cfg, self.fast, rows, w)
    }

    /// What a rung's steps need of the scratch ([`rung_need_of`]).
    fn rung_need(&self, rows: u32, w: u32, c: &RungCaps) -> Need {
        rung_need_of(&self.dims, &self.cfg, rows, w, c)
    }

    /// The rung a step's rows take: when every row is one sampled host token, every row
    /// drafting alike (from position 1 on, when drafting), the smallest rung of that
    /// width that holds them.
    fn rung_for(&self, rows: &[Row]) -> Option<usize> {
        let drafting = self.cfg.draft_tokens > 0;
        let w = rows.first()?.k;
        let uniform = rows.iter().all(|r| {
            r.toks.len() == 1 && r.sample && r.k == w && (!drafting || r.c >= 1) && !r.run.chunked
        });
        if !uniform {
            return None;
        }
        self.rungs
            .iter()
            .enumerate()
            .filter(|(_, g)| g.width == w && g.rows as usize >= rows.len())
            .min_by_key(|(_, g)| g.rows)
            .map(|(i, _)| i)
    }

    /// Runs a padded step's program on rung `g`: in the rung's table, directly or from its
    /// graphs (captured now if it has none at the scratch's generation). A program that is
    /// not the rung's runs eagerly.
    fn run_rung(
        &mut self,
        g: usize,
        prog: &Program,
        chain_logits: &mut [Vec<Vec<f32>>],
    ) -> Result<()> {
        let tables = self.rungs[g].caps.a.list.width;
        let rung = &mut self.rungs[g];
        let i = match rung.progs.iter().position(|p| p.tables == tables) {
            None => {
                debug_assert!(
                    prog.words.len()
                        <= scratch::rung_table_words(&self.dims, &self.cfg, rung.rows, rung.width),
                    "a rung's program past the configuration's bound"
                );
                rung.progs.push(RungProg {
                    tables,
                    ops: prog.ops.clone(),
                    words: prog.words.len(),
                    graphs: Vec::new(),
                    generation: 0,
                });
                rung.progs.len() - 1
            }
            Some(i) if rung.progs[i].ops != prog.ops => {
                self.misfits += 1;
                self.stats.eager += 1;
                return self.run_program(prog, chain_logits);
            }
            Some(i) => i,
        };
        if rung.progs[i].words != prog.words.len() {
            return Err(CudaError::new(
                "a rung's program in a table of another size",
            ));
        }
        if self.rung_table.is_none() {
            let bytes = scratch::rung_table_bytes(&self.dims, &self.cfg);
            self.rung_table = Some(Alloc::new(&self.dev, bytes)?);
        }
        let table = self.rung_table.as_ref().expect("the rungs' table");
        if table.bytes < prog.words.len() * 4 {
            return Err(CudaError::new("a rung's program past the rungs' table"));
        }
        let base = table.addr;
        let was = self.enter(Stage::Upload);
        // SAFETY: any `u32`'s bytes may be read; the table is the rungs', and the stream
        // has run every launch that read its previous contents before this copy runs.
        unsafe {
            let src =
                std::slice::from_raw_parts(prog.words.as_ptr().cast::<u8>(), prog.words.len() * 4);
            self.dev.upload(base, src)?;
        }
        self.enter(was);
        if self.path == DecodePath::Direct {
            self.stats.direct += 1;
            return self.run_ops(&prog.ops, base, chain_logits);
        }
        // The runs of launches between read-backs.
        let mut runs: Vec<Vec<(Op, usize)>> = vec![Vec::new()];
        for (op, at) in &prog.ops {
            if matches!(op, Op::Record(_)) {
                runs.push(Vec::new());
            } else {
                runs.last_mut().expect("a run").push((op.clone(), *at));
            }
        }
        let generation = self.scratch.generation;
        let held = &self.rungs[g].progs[i];
        if held.graphs.is_empty() || held.generation != generation {
            let mut graphs = Vec::new();
            for run in runs.iter().filter(|r| !r.is_empty()) {
                let this = &*self;
                let graph = this.dev.capture(&mut || {
                    for (op, at) in run {
                        this.launch_op(op, base + 4 * *at as u64)?;
                    }
                    Ok(())
                })?;
                graphs.push(graph);
            }
            let held = &mut self.rungs[g].progs[i];
            held.graphs = graphs;
            held.generation = generation;
            self.captures += 1;
        }
        let records: Vec<&Op> = prog
            .ops
            .iter()
            .map(|(op, _)| op)
            .filter(|op| matches!(op, Op::Record(_)))
            .collect();
        let mut graph = 0;
        for (j, run) in runs.iter().enumerate() {
            if !run.is_empty() {
                self.dev
                    .replay(self.rungs[g].progs[i].graphs[graph].as_ref())?;
                graph += 1;
            }
            if let Some(Op::Record(rows)) = records.get(j) {
                for &(d, row) in rows {
                    chain_logits[d].push(self.drafter_logits(row)?);
                }
            }
        }
        self.stats.replay += 1;
        Ok(())
    }

    /// The step's stages over `rows`; per row its produced tokens and the head rows of
    /// their logits. A step that fits a rung runs padded to it, unless decode steps run
    /// eagerly.
    fn run_rows(&mut self, rows: &[Row]) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        self.enter(Stage::Build);
        let real = rows.len();
        let rung = if self.path == DecodePath::Eager {
            None
        } else {
            self.rung_for(rows)
        };
        let padded: Vec<Row>;
        let rows = match rung {
            Some(g) => {
                let (w, n) = (self.rungs[g].width, self.rungs[g].rows as usize);
                padded = rows
                    .iter()
                    .cloned()
                    .chain((real..n).map(|_| self.pad_row(w)))
                    .collect();
                &padded[..]
            }
            None => rows,
        };
        if let Some(g) = rung {
            let k = self.cfg.draft_tokens;
            let last = rows.iter().map(|r| r.p() + k + 1).max().unwrap_or(0);
            let width = self.rung_width(last);
            self.rungs[g].caps = self.rungs[g].caps.with_width(width);
        }
        let caps = rung.map(|g| self.rungs[g].caps);
        match self.build_and_run(rows, real, rung, caps.as_ref()) {
            Err(e) if rung.is_some() && e.to_string().contains("a rung's ") => {
                // A list or the scratch past the rung's reservation: the step runs eagerly.
                self.misfits += 1;
                let rows = &rows[..real];
                self.build_and_run(rows, real, None, None)
            }
            r => r,
        }
    }

    /// [`Self::run_rows`] over `rows`, the first `real` of them real and the rest padding,
    /// on rung `rung` with its `caps`.
    fn build_and_run(
        &mut self,
        rows: &[Row],
        real: usize,
        rung: Option<usize>,
        caps: Option<&RungCaps>,
    ) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
        self.enter(Stage::Build);
        // Padding rows' draws read the first row's logits.
        let al = |i: usize| if i >= real { 0 } else { i };
        let drafting = self.cfg.draft_tokens > 0;
        let bs = self.cfg.block_size;
        let k1 = self.cfg.draft_tokens + 1;
        let draft_rows: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].k > 0).collect();
        let nd = draft_rows.len();
        let width = rows.iter().map(|r| r.k).max().unwrap_or(0);
        let mut t_first = Vec::with_capacity(rows.len());
        let mut t = 0u32;
        for r in rows {
            assert!(
                r.k == 0 || r.toks.len() == 1,
                "a drafting row of more than one host token"
            );
            t_first.push(t);
            t += n32(r.toks.len()) + r.k;
        }
        let dn = n32(nd);
        // The target's runs: each row's host tokens, a drafting row's drafts after them
        // (by lane: the device writes them into the pass's table).
        let mut runs: Vec<Run> = rows.iter().map(|r| r.run.clone()).collect();
        for (d, &i) in draft_rows.iter().enumerate() {
            let r = &rows[i];
            let mut ctx = r.context.clone();
            for &x in &r.toks {
                advance_context(&mut ctx, x);
            }
            let lanes: Vec<u32> = (0..r.k).map(|j| LANE + j * dn + n32(d)).collect();
            let run = &mut runs[i];
            run.contexts.extend(contexts_of(&ctx, &lanes));
            run.host.extend(lanes);
            run.drafts = r.k;
        }
        // The head rows: every sampled row's last host position, then every draft.
        let mut head = Vec::new();
        let mut head_of = vec![None; rows.len()];
        for (i, r) in rows.iter().enumerate() {
            if r.sample {
                head_of[i] = Some(n32(head.len()));
                head.push(t_first[i] + r.p() - r.c);
            }
        }
        let hosts = n32(head.len());
        let mut first_draft = vec![0u32; rows.len()];
        let mut drafts_total = 0;
        for &i in &draft_rows {
            first_draft[i] = drafts_total;
            drafts_total += rows[i].k;
            let r = &rows[i];
            head.extend((1..=r.k).map(|j| t_first[i] + r.p() - r.c + j));
        }
        // The drafter's rows: at each drafting row's host position, from the streams
        // kept before it (`lead`, before the target); over every other row's host
        // positions from 1, from the target's streams (`late`, after it).
        let mut lead = Vec::new();
        let mut late = Vec::new();
        if drafting {
            for (i, r) in rows.iter().enumerate() {
                for s in r.c.max(1)..=r.p() {
                    let hidden = if s == r.c {
                        r.hidden_before.expect("a hidden state before the row")
                    } else {
                        (buf::H_TARGET, t_first[i] + s - 1 - r.c)
                    };
                    let row = DraftRow {
                        slot: r.slot,
                        s,
                        token: r.toks[(s - r.c) as usize],
                        hidden,
                        head: (r.k > 0).then(|| n32(lead.len())),
                    };
                    if r.k > 0 {
                        lead.push(row);
                    } else {
                        late.push(row);
                    }
                }
            }
        }
        // The drafter's passes: the lead over `lead`, each depth of the chain over at most
        // the drafting rows, and the late pass over `late`.
        let drafter = lead.len().max(late.len()).max(nd);
        let mut need = self.need_of(&runs, 0, drafter, head.len());
        need.samples = need
            .samples
            .max(rows.len())
            .max(draft_rows.iter().map(|&i| rows[i].k as usize + 1).sum());
        need.drafting = nd;
        if let Some(g) = rung {
            // A rung's step keeps to what every rung reserved when the path was chosen,
            // so it moves no buffer a rung's graph holds.
            let cap = self.rungs[g].need;
            if !need.within(&cap) {
                return Err(CudaError::new(format!(
                    "a rung's scratch: {need:?} past its {cap:?}"
                )));
            }
            need = cap;
        }
        self.reserve(&need)?;
        self.zero_status()?;
        // An eager step launches each pass once its table is built, and builds the next
        // pass's table while the device runs it; a rung's step uploads its one table and
        // replays its graphs.
        let issue = rung.is_none() && self.overlap;

        let mut prog = Program::default();
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); rows.len()];
        let mut chain_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); nd];
        // The drafter at the drafting rows' host positions and the first drafts, then
        // the chain: depth `j` from the drafts of depth `j - 1` and the drafter's streams
        // there.
        if nd > 0 {
            let (at, w) = self.drafter_at(&lead, false, caps.map(|c| &c.lead))?;
            self.emit(
                &mut prog,
                issue,
                Op::Drafter(Box::new(at)),
                w,
                &mut chain_logits,
            )?;
            let draws: Vec<_> = draft_rows
                .iter()
                .enumerate()
                .map(|(d, &i)| {
                    let r = &rows[i];
                    crate::sampler::SampleRow::new(&r.params, r.p() + 1, n32(al(d)))
                })
                .collect();
            if self.cfg.record {
                let reads = Op::Record((0..nd).map(|d| (d, d)).collect());
                self.emit(&mut prog, issue, reads, Words::default(), &mut chain_logits)?;
            }
            let (a, w) = self.draw_words(&draws);
            self.emit(&mut prog, issue, Op::Draw(a, 0, nd), w, &mut chain_logits)?;
            let mut prev: Vec<u32> = (0..dn).collect();
            for j in 1..width {
                let mut chain = Vec::new();
                let mut now = vec![0u32; nd];
                for (d, &i) in draft_rows.iter().enumerate() {
                    let r = &rows[i];
                    if r.k > j {
                        now[d] = n32(chain.len());
                        chain.push(DraftRow {
                            slot: r.slot,
                            s: r.p() + j,
                            token: LANE + (j - 1) * dn + n32(d),
                            hidden: (buf::H_DRAFT, prev[d]),
                            head: Some(n32(chain.len())),
                        });
                    }
                }
                let (at, w) = self.drafter_at(&chain, false, caps.map(|c| &c.chain))?;
                self.emit(
                    &mut prog,
                    issue,
                    Op::Drafter(Box::new(at)),
                    w,
                    &mut chain_logits,
                )?;
                let draws: Vec<_> = draft_rows
                    .iter()
                    .enumerate()
                    .map(|(d, &i)| {
                        let r = &rows[i];
                        let row = if r.k > j { now[al(d)] } else { 0 };
                        crate::sampler::SampleRow::new(
                            &SamplingParams::greedy(),
                            r.p() + 1 + j,
                            row,
                        )
                    })
                    .collect();
                if self.cfg.record {
                    let reads = draft_rows
                        .iter()
                        .enumerate()
                        .filter(|&(_, &i)| rows[i].k > j)
                        .map(|(d, _)| (d, now[d] as usize))
                        .collect();
                    let reads = Op::Record(reads);
                    self.emit(&mut prog, issue, reads, Words::default(), &mut chain_logits)?;
                }
                let (a, w) = self.draw_words(&draws);
                let draw = Op::Draw(a, j as usize, nd);
                self.emit(&mut prog, issue, draw, w, &mut chain_logits)?;
                prev = now;
            }
        }

        // The target over every row's host tokens and drafts, and the head over the
        // sampled rows and the drafts.
        let (at, words) = self.target_at(&runs, caps.map(|c| &c.a))?;
        self.emit(
            &mut prog,
            issue,
            Op::Target(Box::new(at)),
            words,
            &mut chain_logits,
        )?;
        if !head.is_empty() {
            let (it, w) = self.head_words(&head);
            self.emit(&mut prog, issue, Op::Head(it, 0), w, &mut chain_logits)?;
        }

        // The drafter over the other rows' host positions, and the taps and kept streams
        // at every row's host positions.
        if drafting {
            if !late.is_empty() {
                let (at, w) = self.drafter_at(&late, true, caps.map(|c| &c.lead))?;
                self.emit(
                    &mut prog,
                    issue,
                    Op::Drafter(Box::new(at)),
                    w,
                    &mut chain_logits,
                )?;
            }
            let mut keep = Vec::new();
            for (i, r) in rows.iter().enumerate().take(real) {
                for q in r.c..=r.p() {
                    if (q + 1).is_multiple_of(bs) {
                        let b = self.writable_block(r.slot, DRAFTER, q);
                        keep.push((buf::H_TARGET, t_first[i] + q - r.c, buf::H_TAPS, b));
                    }
                }
                keep.push((
                    buf::H_TARGET,
                    t_first[i] + r.p() - r.c,
                    buf::H_KEPT,
                    r.slot * k1,
                ));
            }
            if !keep.is_empty() {
                let (it, w) = self.hidden_words(&keep, caps.map(|c| c.keep))?;
                self.emit(&mut prog, issue, Op::Hidden(it), w, &mut chain_logits)?;
            }
        }

        // Plain draws and acceptance.
        let mut plain = Vec::new();
        let mut plain_of = vec![None; rows.len()];
        let mut targets = Vec::new();
        let mut accept = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let Some(h) = head_of[al(i)] else { continue };
            if r.k == 0 {
                plain_of[i] = Some(plain.len());
                plain.push(crate::sampler::SampleRow::new(&r.params, r.p() + 1, h));
            } else {
                let first = n32(targets.len());
                targets.push(crate::sampler::SampleRow::new(&r.params, r.p() + 1, h));
                for j in 0..r.k {
                    targets.push(crate::sampler::SampleRow::new(
                        &r.params,
                        r.p() + 1,
                        hosts + first_draft[al(i)] + j,
                    ));
                }
                accept.push((
                    crate::sampler::SampleRow::new(&r.params, r.p() + 1, 0),
                    first,
                    r.k,
                ));
            }
        }
        let (s, w) = self.sample_words(&plain, &targets, &accept);
        self.emit(&mut prog, issue, Op::Sample(s, nd), w, &mut chain_logits)?;
        self.enter(Stage::Launch);
        match rung {
            Some(g) => self.run_rung(g, &prog, &mut chain_logits)?,
            None => {
                self.stats.eager += 1;
                if !issue {
                    self.run_program(&prog, &mut chain_logits)?;
                }
            }
        }
        self.enter(Stage::Readback);
        let rb_len = 1 + plain.len() + accept.len() * (k1 as usize + 1);
        let rb = self.read_u32s(self.s(B::Rb), rb_len)?;
        self.status_read(rb[0], "step")?;
        let lanes = if nd > 0 {
            self.read_u32s(self.s(B::Lanes), width as usize * nd)?
        } else {
            Vec::new()
        };
        self.enter(Stage::Post);
        if nd > 0 {
            for (d, &i) in draft_rows.iter().enumerate() {
                drafts[i] = (0..rows[i].k)
                    .map(|j| lanes[(j * dn) as usize + d])
                    .collect();
                if self.cfg.record && i < real {
                    self.records.push(Qwen4DraftRecord {
                        slot: rows[i].slot,
                        drafts: drafts[i].clone(),
                        chain_logits: std::mem::take(&mut chain_logits[d]),
                    });
                }
            }
        }
        let out_at = 1 + plain.len();
        let counts_at = out_at + accept.len() * k1 as usize;
        let mut produced = Vec::with_capacity(rows.len());
        let mut accepted = vec![0u32; rows.len()];
        let mut d = 0;
        for (i, r) in rows.iter().enumerate().take(real) {
            let toks: Vec<u32> = if !r.sample {
                Vec::new()
            } else if r.k > 0 {
                let n = rb[counts_at + d] as usize;
                assert!(n >= 1 && n <= r.k as usize + 1, "accepted {n} tokens");
                let t = rb[out_at + d * k1 as usize..out_at + d * k1 as usize + n].to_vec();
                d += 1;
                t
            } else {
                vec![rb[1 + plain_of[i].expect("a plain row")]]
            };
            accepted[i] = n32(toks.len().saturating_sub(1));
            let logit_rows = (0..n32(toks.len()))
                .map(|j| {
                    if j == 0 {
                        head_of[i].expect("a sampled row")
                    } else {
                        hosts + first_draft[i] + j - 1
                    }
                })
                .collect();
            produced.push((toks, logit_rows));
        }

        // The drafter's canonical rows at the accepted drafts, the drafts' taps and kept
        // streams.
        if drafting && nd > 0 {
            let mut rewrite = Vec::new();
            let mut keep = Vec::new();
            for &i in draft_rows.iter().filter(|&&i| i < real) {
                let r = &rows[i];
                let streams = |pos: u32| (buf::H_TARGET, t_first[i] + pos - r.c);
                for a in 0..accepted[i] {
                    rewrite.push(DraftRow {
                        slot: r.slot,
                        s: r.e() + a,
                        token: drafts[i][a as usize],
                        hidden: streams(r.p() + a),
                        head: None,
                    });
                }
                for q in r.e()..=r.p() + accepted[i] {
                    if (q + 1).is_multiple_of(bs) {
                        let (hb, hr) = streams(q);
                        keep.push((hb, hr, buf::H_TAPS, self.writable_block(r.slot, DRAFTER, q)));
                    }
                }
                for j in 1..=r.k {
                    let (hb, hr) = streams(r.p() + j);
                    keep.push((hb, hr, buf::H_KEPT, r.slot * k1 + j));
                }
            }
            if !rewrite.is_empty() {
                self.drafter_rows(&rewrite, true)?;
            }
            self.copy_hidden(&keep)?;
            // The tail runs on while the engine plans the next step; the next read of the
            // status word reports it.
            self.unread_status = !rewrite.is_empty() || !keep.is_empty();
        }
        Ok(produced)
    }

    /// Adds `op` over its table `w` to the step: to `prog`, or (`issue`) uploaded into
    /// the table ring and launched now, after the step's earlier passes. A recording
    /// executor's read of the drafter's logits reads them now either way.
    fn emit(
        &mut self,
        prog: &mut Program,
        issue: bool,
        op: Op,
        w: Words,
        chain_logits: &mut [Vec<Vec<f32>>],
    ) -> Result<()> {
        if !issue {
            prog.push(op, w);
            return Ok(());
        }
        let was = self.enter(Stage::Launch);
        if let Op::Record(rows) = &op {
            for &(d, row) in rows {
                chain_logits[d].push(self.drafter_logits(row)?);
            }
        } else {
            let tb = self.upload_table(&w)?;
            self.launch_op(&op, tb)?;
        }
        self.enter(was);
        Ok(())
    }

    /// What the idle scrub zeroes: the scratch, the rungs' tables, and what padding rows
    /// leave data in ([`Self::pad_ranges`]).
    fn idle_ranges(&self) -> Vec<(u64, usize)> {
        let mut r = self.scratch.ranges();
        r.extend(self.rung_tables());
        r.extend(self.pad_ranges());
        r
    }

    fn rung_tables(&self) -> Vec<(u64, usize)> {
        self.rung_table.iter().map(|t| (t.addr, t.bytes)).collect()
    }

    /// Zeroes every buffer a step leaves its working data in ([`Self::idle_ranges`]). Run
    /// by the first rowless step after a step with rows.
    fn idle_scrub(&mut self) -> Result<()> {
        self.settle_status()?;
        for (a, n) in self.idle_ranges() {
            // SAFETY: ranges of live allocations of this executor.
            unsafe { self.dev.zero(a, n)? };
        }
        self.scratch.scrubbed();
        self.idle_scrubs += 1;
        self.dev.synchronize()?;
        // SAFETY: the queue has drained, so no copy reads the mirror.
        unsafe { self.zero_ring_mirror() };
        Ok(())
    }

    /// Zeroes the table ring's pinned mirror.
    ///
    /// # Safety
    ///
    /// No queued copy reads it: the queue has drained, or the device has failed.
    unsafe fn zero_ring_mirror(&mut self) {
        if let Some(m) = &self.ring_mirror {
            // SAFETY: the whole allocation; the caller's.
            unsafe { std::ptr::write_bytes(m.ptr, 0, m.bytes) };
        }
    }

    /// Zeroes every allocation that can hold request data, whole, and waits for it: the
    /// scratch, the KV pools with their indexer keys and taps, the state buffers, every
    /// slot's live image, tail and kept streams, and the host tier. Every block, buffer
    /// and slot is left as a new executor's: for teardown (dropping the executor runs it)
    /// and tests. On a device error the host tier is still zeroed, and the first error is
    /// returned.
    pub fn scrub_all(&mut self) -> Result<()> {
        let tail = self.settle_status();
        self.scratch.scrubbed();
        let mut ranges = self.scratch.ranges();
        ranges.extend(self.rung_tables());
        ranges.extend(self.pools.device_ranges());
        for a in [
            &self.live,
            &self.tails_conv,
            &self.tails_ab,
            &self.tails_ng,
            &self.hiddens,
            &self.done,
        ] {
            ranges.push((a.addr, a.bytes));
        }
        let mut device = tail;
        for (a, n) in ranges {
            // SAFETY: ranges of live allocations of this executor.
            device = device.and(unsafe { self.dev.zero(a, n) });
        }
        let drained = self.dev.synchronize();
        // SAFETY: the queue has drained, or the device failed and runs nothing, so no
        // copy reads or writes the host tier.
        unsafe { self.pools.scrub_host() };
        // SAFETY: as the host tier.
        unsafe { self.zero_ring_mirror() };
        device.and(drained)?;
        for slot in &mut self.tables {
            for g in slot {
                g.fill(NULL_BLOCK);
            }
        }
        self.slots.fill(SlotRec::default());
        self.pools.forget_device();
        self.had_rows = false;
        self.init_seat_tables()
    }

    /// The step scratch the executor holds now, in [`scratch_bound`]'s parts: every buffer
    /// but the table ring, the ring, the decode rungs' tables, the seats' resident tables
    /// (and the largest buffer).
    /// Each part at most the bound's of the configuration.
    pub fn scratch_held(&self) -> ScratchBound {
        let ranges = self.scratch.ranges();
        let ring = program::B::Tb as usize;
        let buffers = ranges
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != ring)
            .map(|(_, &(_, b))| b as u64)
            .sum();
        let rung_tables = self.rung_table.as_ref().map_or(0, |t| t.bytes as u64);
        ScratchBound {
            buffers,
            table_ring: ranges[ring].1 as u64,
            rung_tables,
            seat_tables: self.seat_tables.alloc.bytes as u64,
            largest: ranges
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != ring)
                .map(|(_, &(_, b))| b as u64)
                .max()
                .unwrap_or(0),
        }
    }

    /// Idle scrubs run so far.
    pub fn idle_scrubs(&self) -> u64 {
        self.idle_scrubs
    }

    /// How uniform decode steps run. `Replay` needs a device that captures its launches.
    /// Off the eager path the scratch is grown at once to every rung's needs, so no rung's
    /// step moves a buffer another rung's graph holds.
    pub fn set_decode_path(&mut self, path: DecodePath) -> Result<()> {
        if path == DecodePath::Replay && !self.dev.q4_graphs() {
            return Err(CudaError::new(
                "this device captures no graphs of Qwen4's launches",
            ));
        }
        if path != DecodePath::Eager {
            let need = self
                .rungs
                .iter()
                .fold(Need::default(), |n, r| n.max(r.need));
            self.reserve(&need)?;
        }
        self.path = path;
        Ok(())
    }

    /// Steps run by each path.
    pub fn decode_stats(&self) -> DecodeStats {
        self.stats
    }

    /// The host time every step has spent in each stage, by its target rows.
    pub fn host_times(&self) -> &HostTimes {
        &self.times
    }

    /// Steps that fit a rung but ran eagerly: a list or the scratch past the rung's
    /// reservation, or a program other than the rung's.
    pub fn rung_misfits(&self) -> u64 {
        self.misfits
    }

    /// Rungs captured so far (again each time a scratch buffer has moved).
    pub fn graph_captures(&self) -> u64 {
        self.captures
    }

    /// Rungs' programs holding graphs (one a rung and table width it has met):
    /// [`Qwen4CudaExecutor::graph_captures`] past it counts those captured again.
    pub fn captured_rungs(&self) -> u64 {
        self.rungs
            .iter()
            .flat_map(|r| &r.progs)
            .filter(|p| !p.graphs.is_empty())
            .count() as u64
    }

    /// The rungs: `(draft width, rows)`.
    pub fn rungs(&self) -> Vec<(u32, u32)> {
        self.rungs.iter().map(|r| (r.width, r.rows)).collect()
    }
}

/// Dropping the executor zeroes everything [`Qwen4CudaExecutor::scrub_all`] covers before
/// the memory is freed. Best effort: on a failed device the device writes fail too; the
/// host tier is zeroed all the same.
impl<D: Qwen4Device> Drop for Qwen4CudaExecutor<D> {
    fn drop(&mut self) {
        let _ = self.scrub_all();
    }
}

impl<D: Qwen4Device> Executor for Qwen4CudaExecutor<D> {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.cfg.span_hybrid.then_some(CHUNK)
    }

    fn execute(&mut self, step: &StepInput) -> std::result::Result<StepOutput, ExecutorError> {
        self.steps += 1;
        if n32(step.seqs.len()) > step.bucket.max_seqs
            || step.query_tokens() > step.bucket.max_tokens
        {
            return Err(ExecutorError("batch exceeds its bucket".into()));
        }
        self.step(step).map_err(ex)
    }
}

// ---- what the tests read back ----

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    fn read_words(&self, addr: u64, bytes: usize) -> Vec<u32> {
        self.read_u32s(addr, bytes / 4).expect("download")
    }

    /// A state buffer's image as words, in its cipher's order: the data, then the tag
    /// (the reference executor's `block_image` of the state pool, word for word).
    pub fn state_image(&self, b: u32) -> Vec<u32> {
        let data = self.pools.data_bytes;
        let mut w = self.read_words(self.state_addr(b), data);
        w.extend(self.read_words(self.state_addr(b) + data as u64, 4));
        w
    }

    /// A block's image as words: every range of it [`Self::block_is_zero`] reads, in
    /// order.
    pub fn block_image(&self, group: u32, b: u32) -> Vec<u32> {
        self.pools
            .block_ranges(group, b)
            .into_iter()
            .flat_map(|(a, n)| self.read_words(a, n))
            .collect()
    }

    /// Whether a block (or a state buffer, at the state pool's index) is all zero bytes
    /// and not encrypted.
    pub fn block_is_zero(&self, group: u32, b: u32) -> bool {
        !self.block_is_encrypted(group, b)
            && self
                .pools
                .block_ranges(group, b)
                .into_iter()
                .all(|(a, n)| self.read_words(a, n).iter().all(|&x| x == 0))
    }

    pub fn block_is_encrypted(&self, group: u32, b: u32) -> bool {
        self.pools.is_encrypted(group, b)
    }

    pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
        self.pools.host_block_is_zero(group, host)
    }

    pub fn host_block_is_encrypted(&self, group: u32, host: u32) -> bool {
        self.pools.host_is_encrypted(group, host)
    }

    /// Whether every buffer the idle scrub covers reads back zero, the table ring's
    /// pinned mirror with them.
    pub fn scratch_is_zero(&self) -> bool {
        // SAFETY: the mirror's whole allocation; between steps no copy reads it.
        let mirror = self.ring_mirror.as_ref().is_none_or(|m| {
            unsafe { std::slice::from_raw_parts(m.ptr, m.bytes) }
                .iter()
                .all(|&b| b == 0)
        });
        mirror
            && self
                .idle_ranges()
                .into_iter()
                .all(|(a, n)| self.read_words(a, n & !3).iter().all(|&x| x == 0))
    }

    /// Whether a slot holds no per-sequence state: no block mapped, no base, and its live
    /// image, tail and kept streams all zero.
    pub fn slot_state_is_zero(&self, slot: Slot) -> bool {
        let s = slot as usize;
        let (h, hn) = self.hidden_range(slot);
        self.tables[s].iter().flatten().all(|&b| b == NULL_BLOCK)
            && self.slots[s].base.is_none()
            && self
                .read_words(self.live_addr(slot), self.pools.image_stride)
                .iter()
                .all(|&x| x == 0)
            && self
                .tail_ranges(slot)
                .into_iter()
                .all(|(a, n)| self.read_words(a, n).iter().all(|&x| x == 0))
            && self.read_words(h, hn).iter().all(|&x| x == 0)
    }

    /// The state pool's index in maintenance.
    pub fn state_pool_index(&self) -> u32 {
        self.pools.state_pool()
    }
}
