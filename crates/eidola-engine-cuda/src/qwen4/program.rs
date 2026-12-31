//! The Qwen4 executor's launches over its scratch: the step tables, the row copies, and
//! the forwards of the target and the drafter, each a sequence of the kernel families'
//! launches over every row of a pass.
//!
//! Every per-pass value the launches read (token ids, positions, KV targets, page tables,
//! DeltaNet sequences, copy items, sample rows) is packed into a table of 32-bit words
//! ([`Words`]) and uploaded once before the pass. In the exact profile a sparse-attention
//! layer reads its selection back (the groups each row reads,
//! `eidola_qwen4_index_select`'s output), gathers the selected keys and values into a
//! scratch pool of one block a row, and runs the exact attention core over it, a row's
//! list in ascending position: the order the reference attends in. In the fast profile
//! the pass's FA2 plan over the rows' lists is in its table, and each layer writes its
//! selection's pages into it and runs FA2 ([`super::list`]).
//!
//! The scratch buffers grow to what a pass needs ([`Grow`]); a buffer they replace is
//! zeroed first, and the idle scrub zeroes them all.

use eidola_engine::executor::Slot;
use eidola_engine::sampling::Stream;
use eidola_engine::spec::NULL_BLOCK;

use super::super::abi::{
    DnInParams, DnNormParams, DnOutParams, DnRows, GatherGroupsParams, IndexKeyParams,
    IndexScoreParams, IndexSelectParams, Lin8ExpertParams, MIX_BF16, MIX_NONE, MIX_PARTS,
    MixActParams, MixInParams, MixOutParams, MixerUpParams, MoeFinalizeParams, NgramGateParams,
    NgramGatherParams, NgramInjectParams, PermuteGatherParams, QuantGatherParams, RouteParams,
    SkinnyRouteParams, SwigluQuantParams,
};
use super::super::cutlass::{
    Bf16Route, ExpertGemm, ExpertGemmArgs, ExpertRoute, PermuteArgs, bf16_form_in, bf16_kind_in,
    bf16_route, skinny_params,
};
use super::super::gdn_chunk::{GdnChunkParams, slice_for};
use super::super::kernels::mixer_up_grid;
use super::super::list::{
    Gather, ListAttnArgs, ListPagesArgs, PagesAttnArgs, list_layer, partials_per_query, pool_rows,
};
use super::super::weights::{
    AttentionW, Bf16W, BlockW, DeltaNetW, ExpertsW, LayerW, MixerW, MoeW, NgramW,
};
use super::*;
use crate::cutlass::gemm::GemmKind;
use crate::cutlass::grouped::GroupArrays;
use crate::deltanet::{DN_SHORT_RUN, DnPrepParams, DnRecParams};
use crate::fa2::d256::Fa2Args;
use crate::fa2::plan::{Partials, PassCaps, PlanView};
use crate::memory::{Alloc, DeviceMemory, HostAlloc};
use crate::permute::{PERMUTE_GROUPS, PERMUTE_SCRATCH_WORDS, psum_rows};
use crate::qwen::abi::{
    COPY_BUFFERS, COPY_GROUPS, CopyGroup, CopyParams, EmbedParams, GATE_SIGMOID, GATE_SWIGLU,
    GateParams, KvWriteParams, LinearParams, NormParams, RoundParams,
};
use crate::qwen::kernels::{AcceptLaunch, SampleArgs};
use crate::qwen_sampler::{accept_work_bytes, sample_work_bytes};

/// Rows up to which the fast profile's mixer runs its activations, up projection and
/// block input as one launch: past them every block's own copy of the activations costs
/// more than the two launches it saves (on a B200 the one launch is the faster at one
/// row only).
pub(super) const MIXER_FUSED_ROWS: usize = 1;

/// Rows up to which the fast profile runs the router's logits and the router as one
/// launch (`eidola_qwen4_skinny_route`): none. Its last block routes the rows one after
/// another on one warp, about 17 to 18 us a row on a B200 (inferred from whole steps'
/// times, not timed alone) against about 4.5 us for the router's own launch, so it is
/// the slower at every row count. The kernel bench's `q4_route_fused` line times both
/// at 1 to 8 rows.
pub(super) const ROUTE_FUSED_ROWS: usize = 0;

/// A device buffer grown to what a pass needs. The buffer it replaces is zeroed (and the
/// device drained) before it is freed: it may hold request data.
pub(super) struct Grow {
    a: Alloc,
}

impl Grow {
    fn new<D: DeviceMemory + ?Sized>(dev: &D) -> Result<Grow> {
        Ok(Grow {
            a: Alloc::new(dev, 8)?,
        })
    }

    /// Grows the buffer to hold `bytes`, zeroing the one it replaces; whether it grew (a
    /// new buffer holds zeros).
    fn ensure<D: DeviceMemory + ?Sized>(&mut self, dev: &D, bytes: usize) -> Result<bool> {
        if self.a.bytes < bytes {
            // SAFETY: the whole of the old buffer.
            unsafe { dev.zero(self.a.addr, self.a.bytes)? };
            dev.synchronize()?;
            self.a = Alloc::new(dev, bytes.next_power_of_two())?;
            return Ok(true);
        }
        Ok(false)
    }

    /// [`Self::ensure`] to exactly `bytes`: a buffer that grows once, to its one size.
    fn ensure_exact<D: DeviceMemory + ?Sized>(&mut self, dev: &D, bytes: usize) -> Result<bool> {
        if self.a.bytes < bytes {
            // SAFETY: the whole of the old buffer.
            unsafe { dev.zero(self.a.addr, self.a.bytes)? };
            dev.synchronize()?;
            self.a = Alloc::new(dev, bytes)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn addr(&self) -> u64 {
        self.a.addr
    }

    pub(super) fn range(&self) -> (u64, usize) {
        (self.a.addr, self.a.bytes)
    }
}

/// Where a projection's consumer reads it: BF16 rows, or the fast profile's split
/// products, `splits` arrays of `rows` f32 rows it sums in order.
#[derive(Clone, Copy, Debug)]
pub(super) enum Out {
    Bf16(u64),
    Parts { at: u64, splits: u32, rows: u32 },
}

/// The weight whose product is a block's output.
fn block_out(b: &BlockW) -> &Bf16W {
    match b {
        BlockW::DeltaNet(w) => &w.out,
        BlockW::Attention(w) => &w.o,
    }
}

/// The scratch buffers, by index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum B {
    /// The target's streams, `[rows, streams · hidden]` BF16.
    H,
    /// A mixer's normed streams.
    Hn,
    /// A mixer's `[down ‖ inject]` products, its activations, its stream weights (the
    /// block's and the MoE's), its up product.
    Mx,
    Ma,
    Ba,
    Bm,
    Mu,
    /// A block's input and output, `[rows, hidden]` BF16.
    X,
    Y,
    /// A layer's stacked projection.
    Proj,
    /// The DeltaNet's widened new rows, its staged conv rows and `a`/`b` rows, its
    /// prepared queries, keys, values and gates, its recurrence's output by staged
    /// position and by token row, and its gated norm.
    NewF,
    AbN,
    Conv,
    AbS,
    Dq,
    Dk,
    Dv,
    Dbeta,
    Dalpha,
    Do,
    ORows,
    Nrm,
    /// The n-gram injection's embedding, key and value, staged convolution rows, gate.
    NgE,
    NgK,
    NgV,
    NgC,
    NgG,
    /// The attention's rotated keys, queries, index queries, scores, selections and
    /// their counts, their pages (each row's at most a page a selected position, written
    /// by each layer), its core's output and the gated output, the gathered keys and
    /// values, the core's scores, the drafter's compression staging.
    Kr,
    Q,
    Iq,
    Sc,
    Gr,
    Cnt,
    Pg,
    Ao,
    Ag,
    Scr,
    Asc,
    Xst,
    /// The router's choices and weights, the experts' codes and scales, their gate and
    /// up products, their outputs, the shared expert's SwiGLU and output.
    Exp,
    Ew,
    Codes,
    Scales,
    Gu,
    Ey,
    Sh,
    Z,
    /// Stream weights of one (the drafter's input sum).
    Ones,
    /// The drafter's streams, its input streams, their norm, its embedding, normed
    /// embedding and projected embedding.
    Dh,
    Dsrc,
    Dhn,
    De,
    Den,
    De1,
    /// The final mixers' outputs (the target's, the drafter's) and the head's input.
    Xf,
    Dxf,
    Hin,
    /// The target's logits, a row per head row.
    Lt,
    /// The drafter's logits, a row per drafting row: a drafting row is one host
    /// position, so its lead pass and each chain depth give it one head row each.
    Ld,
    /// Distributions: plain rows', drafting rows' targets', the drafts'.
    Pplain,
    Ptgt,
    Qd,
    /// The drafts, `[depth][drafting rows]`.
    Lanes,
    Swork,
    Awork,
    /// Zero conv rows and zero n-gram rows (never written).
    Zc,
    Zn,
    /// The read-back: the status word, the plain draws, accepted tokens, their counts.
    Rb,
    /// The fast profile's split products, `[splits][rows][n]` f32.
    Parts,
    /// The fast profile's placement of the routed pairs: each pair's row, each expert's
    /// end row, the placement's counts; the grouped GEMM's arrays and workspace.
    RowOf,
    Ends,
    Place,
    Groups,
    Gws,
    /// The fast attention's partial states (BF16 outputs, f32 log-sum-exps) and its
    /// sinks (`-inf`, none).
    PartV,
    PartS,
    Sink,
    /// The pass table and the attention's gather table.
    Tb,
    Tl,
    /// The rows a padded list's inert copies copy onto themselves ([`Item::pad`]).
    Pad,
}

pub(super) const BUFFERS: usize = B::Pad as usize + 1;

/// Table parts in the ring start at multiples of this many bytes.
pub(super) const TABLE_ALIGN: usize = 256;
/// The table ring's least size.
pub(super) const TABLE_RING_MIN: usize = 1 << 20;

/// The table widths a decode rung's steps take ([`Qwen4CudaExecutor::rung_width`]).
pub(super) const RUNG_TABLE_WIDTHS: u32 = 6;

/// Rows the sparse attention gathers at once.
pub(super) const ATTN_CHUNK: usize = 32;

/// What a pass needs of the scratch.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Need {
    pub rows: usize,
    pub staged: usize,
    pub conv_rows: usize,
    pub ng_rows: usize,
    pub head: usize,
    pub close: usize,
    pub samples: usize,
    pub drafting: usize,
    /// Inert copies in a padded list.
    pub pad: usize,
}

impl Need {
    /// Whether every field is at most `bound`'s.
    pub(super) fn within(&self, bound: &Need) -> bool {
        self.rows <= bound.rows
            && self.staged <= bound.staged
            && self.conv_rows <= bound.conv_rows
            && self.ng_rows <= bound.ng_rows
            && self.head <= bound.head
            && self.close <= bound.close
            && self.samples <= bound.samples
            && self.drafting <= bound.drafting
            && self.pad <= bound.pad
    }

    /// Each field the larger of the two.
    pub(super) fn max(self, o: Need) -> Need {
        Need {
            rows: self.rows.max(o.rows),
            staged: self.staged.max(o.staged),
            conv_rows: self.conv_rows.max(o.conv_rows),
            ng_rows: self.ng_rows.max(o.ng_rows),
            head: self.head.max(o.head),
            close: self.close.max(o.close),
            samples: self.samples.max(o.samples),
            drafting: self.drafting.max(o.drafting),
            pad: self.pad.max(o.pad),
        }
    }
}

/// The scratch.
pub(super) struct Scratch {
    bufs: Vec<Grow>,
    /// Whether [`B::Ones`] holds its ones and [`B::Sink`] its `-inf`s: not on a new
    /// buffer nor after an idle scrub, which zero them like every other.
    constants: bool,
    /// The first free byte of the table ring [`B::Tb`].
    table_at: usize,
    /// Counts the buffers' moves: a graph captured at another count names a buffer that
    /// has moved.
    pub(super) generation: u64,
}

impl Scratch {
    pub(super) fn new<D: DeviceMemory + ?Sized>(dev: &D) -> Result<Scratch> {
        Ok(Scratch {
            bufs: (0..BUFFERS)
                .map(|_| Grow::new(dev))
                .collect::<Result<_>>()?,
            constants: false,
            table_at: 0,
            generation: 0,
        })
    }

    pub(super) fn a(&self, b: B) -> u64 {
        self.bufs[b as usize].addr()
    }

    pub(super) fn ranges(&self) -> Vec<(u64, usize)> {
        self.bufs.iter().map(Grow::range).collect()
    }

    /// Marks [`B::Ones`] and [`B::Sink`] zero, after a scrub of every range.
    pub(super) fn scrubbed(&mut self) {
        self.constants = false;
    }
}

/// What the scratch's sizes depend on besides a pass's needs and the model's
/// dimensions: the profile, the fast profile's widest split product (f32 values a row),
/// the grouped GEMM's workspace (the device's), the draft width and the sampleable
/// vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScratchParams {
    pub fast: bool,
    pub parts_width: usize,
    pub grouped_workspace: usize,
    pub depth: usize,
    pub sampleable_vocab_size: usize,
}

/// Rows of the experts' activations for `rows` routed rows: their pairs in order
/// (exact), or the placement's expert runs, each rounded to 128 rows (fast).
pub(super) fn m_pad_of(d: &Dims, fast: bool, rows: usize) -> usize {
    let pairs = rows * d.top_k as usize;
    if fast {
        psum_rows(rows.max(1), d.top_k as usize)
    } else {
        pairs.next_multiple_of(4).max(4)
    }
}

/// The widest copy group's row, in words.
pub(super) fn copy_width_of(d: &Dims) -> usize {
    [
        d.conv_dim() as usize,
        d.sw() as usize,
        d.value_dim() as usize,
        2 * d.v_heads as usize,
        d.hidden as usize,
        d.ix_dim as usize,
    ]
    .into_iter()
    .max()
    .unwrap_or(1)
}

/// The bytes each scratch buffer holds for a pass of `n`: what
/// [`Qwen4CudaExecutor::reserve`] grows each buffer to, and what the configuration's
/// bound counts ([`super::scratch`]). The table ring [`B::Tb`] is sized by its tables.
pub(super) fn buffer_bytes(d: &Dims, p: &ScratchParams, n: &Need) -> [(B, usize); BUFFERS] {
    let (r, sw, hid) = (n.rows.max(1), d.sw() as usize, d.hidden as usize);
    let m_pad = m_pad_of(d, p.fast, r);
    let vocab = d.vocab as usize;
    let ns = p.sampleable_vocab_size;
    let k1 = p.depth + 1;
    let chunk = r.min(ATTN_CHUNK);
    let lcap = d.list_cap() as usize;
    let kvw = d.kv_width() as usize;
    let qw = (d.q_heads * d.head_dim) as usize;
    let (fast, exact) = (usize::from(p.fast), usize::from(!p.fast));
    let partials = r * partials_per_query(d.list_cap()) as usize;
    let cd = d.conv_dim() as usize;
    let vdim = d.value_dim() as usize;
    let depth = p.depth;
    [
        (B::H, r * sw * 2),
        (B::Hn, r * sw * 2),
        (B::Mx, r * (d.rank + d.streams) as usize * 2),
        (B::Ma, r * d.rank as usize * 2),
        (B::Ba, r * d.streams as usize * 2),
        (B::Bm, r * d.streams as usize * 2),
        (B::Mu, r * sw * 2),
        (B::X, r * hid * 2),
        (B::Y, r * hid * 2),
        (B::Proj, r * d.proj_max() * 2),
        (B::NewF, r * cd * 4),
        (B::AbN, r * 2 * d.v_heads as usize * 4),
        (B::Conv, n.conv_rows.max(4) * cd * 4),
        (B::AbS, n.staged.max(1) * 2 * d.v_heads as usize * 4),
        (
            B::Dq,
            n.staged.max(1) * d.k_heads as usize * KEY_DIM as usize * 4,
        ),
        (
            B::Dk,
            n.staged.max(1) * d.k_heads as usize * KEY_DIM as usize * 4,
        ),
        (B::Dv, n.staged.max(1) * vdim * 4),
        (B::Dbeta, n.staged.max(1) * d.v_heads as usize * 4),
        (B::Dalpha, n.staged.max(1) * d.v_heads as usize * 4),
        (B::Do, n.staged.max(1) * vdim * 4),
        (B::ORows, r * vdim * 4),
        (B::Nrm, r * vdim * 2),
        (B::NgE, r * d.ng_width as usize * 2),
        (B::NgK, r * sw * 2),
        (B::NgV, r * hid * 2),
        (B::NgC, n.ng_rows.max(1) * sw * 4),
        (B::NgG, r * sw * 2),
        (B::Kr, r * kvw * 2),
        (B::Q, r * (d.q_heads * d.head_dim) as usize * 2),
        (B::Iq, r * (d.ix_heads * d.ix_dim) as usize * 2),
        (B::Sc, r * d.table_width() as usize * 4),
        (B::Gr, r * d.list_stride() as usize * 4),
        (B::Cnt, r * 4),
        (B::Pg, r * lcap * 4),
        (B::Ao, r * (d.q_heads * d.head_dim) as usize * 2),
        (B::Ag, r * (d.q_heads * d.head_dim) as usize * 2),
        (B::Scr, exact * chunk * 2 * lcap * kvw * 2),
        (B::Asc, exact * chunk * d.q_heads as usize * lcap * 4),
        (
            B::Xst,
            n.close.max(1) * (d.group + 1) as usize * d.ix_dim as usize * 2,
        ),
        (B::Exp, r * d.top_k as usize * 4),
        (B::Ew, r * d.top_k as usize * 4),
        (B::RowOf, if p.fast { r * d.top_k as usize * 4 } else { 0 }),
        (B::Ends, if p.fast { PERMUTE_GROUPS * 4 } else { 0 }),
        (B::Place, if p.fast { PERMUTE_SCRATCH_WORDS * 4 } else { 0 }),
        // The gate and up GEMM's arrays, then the down's.
        (
            B::Groups,
            if p.fast {
                2 * GroupArrays { groups: d.experts }
                    .bytes()
                    .next_multiple_of(256)
            } else {
                0
            },
        ),
        (B::Gws, if p.fast { p.grouped_workspace } else { 0 }),
        (B::Codes, m_pad * hid.max(d.inter as usize)),
        (B::Scales, m_pad * hid.max(d.inter as usize) / 128 * 4),
        (B::Gu, m_pad * 2 * d.inter as usize * 2),
        (B::Ey, m_pad * hid * 2),
        (B::Sh, r * d.shared as usize * 2),
        (B::Z, r * hid * 2),
        (B::Ones, r * d.streams as usize * 2),
        (B::Dh, r * sw * 2),
        (B::Dsrc, r * sw * 2),
        (B::Dhn, r * sw * 2),
        (B::De, r * hid * 2),
        (B::Den, r * hid * 2),
        (B::De1, r * hid * 2),
        (B::Xf, r * hid * 2),
        (B::Dxf, r * hid * 2),
        (B::Hin, n.head.max(1) * hid * 2),
        (B::Lt, n.head.max(1) * vocab * 4),
        (B::Ld, n.drafting.max(1) * vocab * 4),
        (B::Pplain, n.samples.max(1) * ns * 8),
        (B::Ptgt, n.samples.max(1) * ns * 8),
        (B::Qd, depth.max(1) * n.drafting.max(1) * ns * 8),
        (B::Lanes, depth.max(1) * n.drafting.max(1) * 4),
        (B::Swork, sample_work_bytes(n.samples.max(r))),
        (B::Awork, accept_work_bytes(n.drafting, k1)),
        (B::Zc, 3 * cd * 4),
        (B::Zn, d.ng_hist.max(1) as usize * sw * 4),
        (B::Rb, (1 + n.samples + n.drafting * (k1 + 1)) * 4),
        (B::Parts, r * p.parts_width * 4),
        (B::PartV, fast * partials * qw * 2),
        (B::PartS, fast * partials * d.q_heads as usize * 4),
        (B::Sink, fast * d.q_heads as usize * 4),
        (B::Tb, 0),
        (B::Tl, exact * late_words(chunk, lcap) * 4),
        (B::Pad, n.pad * copy_width_of(d) * 4),
    ]
}

/// An array of a table: its first word and its length in elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Arr {
    pub at: usize,
    pub len: usize,
}

/// A copy launch's item arrays in a table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ItemsAt {
    pub src_buf: Arr,
    pub src_row: Arr,
    pub dst_buf: Arr,
    pub dst_row: Arr,
    pub items: usize,
}

/// One row copy: row `src.1` of buffer `src.0` to row `dst.1` of buffer `dst.0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Item {
    pub src: (u32, u32),
    pub dst: (u32, u32),
}

impl Item {
    pub fn new(sb: u32, sr: u32, db: u32, dr: u32) -> Item {
        Item {
            src: (sb, sr),
            dst: (db, dr),
        }
    }

    /// The inert item `i` of a padded list: row `i` of [`B::Pad`] onto itself, a row no
    /// other item names.
    pub fn pad(i: usize) -> Item {
        let i = n32(i);
        Item::new(buf::PAD, i, buf::PAD, i)
    }
}

/// A list past what its rung reserves: the step runs eagerly.
pub(super) fn past_cap(what: &str, n: usize, cap: usize) -> CudaError {
    CudaError::new(format!("a rung's {what}: {n} past its {cap}"))
}

/// A copy group of a launch: its items, its width in words, its buffers (address, rows).
pub(super) type CopyGroupAt<'a> = (&'a ItemsAt, usize, &'a [(u64, u64)]);

/// A table being packed: arrays of plain data at 16-byte boundaries.
#[derive(Default)]
pub(super) struct Words {
    pub w: Vec<u32>,
}

impl Words {
    pub fn pod<T: Copy>(&mut self, v: &[T]) -> Arr {
        let at = self.w.len().next_multiple_of(4);
        self.w.resize(at, 0);
        let bytes = std::mem::size_of_val(v);
        // SAFETY: plain data, read as bytes.
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), bytes) };
        let mut words = vec![0u32; bytes.div_ceil(4)];
        // SAFETY: `words` holds at least `bytes` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes);
        }
        self.w.extend(words);
        Arr { at, len: v.len() }
    }

    /// `v`, then (to `cap`, when given) zeros.
    pub fn pod_to<T: Copy + Default>(
        &mut self,
        v: &[T],
        cap: Option<usize>,
        what: &str,
    ) -> Result<Arr> {
        let Some(cap) = cap else {
            return Ok(self.pod(v));
        };
        if v.len() > cap {
            return Err(past_cap(what, v.len(), cap));
        }
        let mut p = v.to_vec();
        p.resize(cap, T::default());
        Ok(self.pod(&p))
    }

    /// `it`, then (to `cap`, when given) inert items ([`Item::pad`]).
    pub fn items_to(&mut self, it: &[Item], cap: Option<usize>, what: &str) -> Result<ItemsAt> {
        let Some(cap) = cap else {
            return Ok(self.items(it));
        };
        if it.len() > cap {
            return Err(past_cap(what, it.len(), cap));
        }
        let mut p = it.to_vec();
        p.extend((it.len()..cap).map(Item::pad));
        Ok(self.items(&p))
    }

    pub fn items(&mut self, it: &[Item]) -> ItemsAt {
        let col = |f: fn(&Item) -> u32| it.iter().map(f).collect::<Vec<u32>>();
        ItemsAt {
            src_buf: self.pod(&col(|i| i.src.0)),
            src_row: self.pod(&col(|i| i.src.1)),
            dst_buf: self.pod(&col(|i| i.dst.0)),
            dst_row: self.pod(&col(|i| i.dst.1)),
            items: it.len(),
        }
    }
}

/// Copy buffers by row width; a launch binds each index to its buffer.
pub(super) mod buf {
    /// Rows of `conv_dim` f32 at a DeltaNet layer: state images, live images, the tail,
    /// the staged rows, the new rows (the projection's BF16 rows in the DeltaNet's step),
    /// zero rows.
    pub const C_STATES: u32 = 0;
    pub const C_LIVE: u32 = 1;
    pub const C_TAIL: u32 = 2;
    pub const C_CONV: u32 = 3;
    pub const C_NEW: u32 = 4;
    pub const C_ZERO: u32 = 5;
    /// Rows of `2 · v_heads` f32: the tail, the staged rows, the new rows (as `C_NEW`).
    pub const A_TAIL: u32 = 0;
    pub const A_STAGED: u32 = 1;
    pub const A_NEW: u32 = 2;
    /// Rows of `v_heads · v_dim` f32: by staged position, by token row.
    pub const O_STAGED: u32 = 0;
    pub const O_ROWS: u32 = 1;
    /// Rows of `streams · hidden` f32 at an injection: state images, live images, the
    /// tail, the staged rows, zero rows.
    pub const N_STATES: u32 = 0;
    pub const N_LIVE: u32 = 1;
    pub const N_TAIL: u32 = 2;
    pub const N_CONV: u32 = 3;
    pub const N_ZERO: u32 = 4;
    /// Rows of `streams · hidden` BF16: the slots' kept streams, the drafter's taps, the
    /// target's streams, the drafter's streams, the drafter's input.
    pub const H_KEPT: u32 = 0;
    pub const H_TAPS: u32 = 1;
    pub const H_TARGET: u32 = 2;
    pub const H_DRAFT: u32 = 3;
    pub const H_DST: u32 = 4;
    /// Rows of `hidden` BF16: the final mixers' outputs, the head's input.
    pub const X_TARGET: u32 = 0;
    pub const X_DRAFT: u32 = 1;
    pub const X_HEAD: u32 = 2;
    /// Rows of an index key: a group's X plane, the compression staging.
    pub const X_POOL: u32 = 0;
    pub const X_STAGE: u32 = 1;
    /// Words: the drafts' lanes, a pass's table.
    pub const L_LANES: u32 = 0;
    pub const L_TABLE: u32 = 1;
    /// Every copy launch's last buffer: the pad rows ([`super::B::Pad`]).
    pub const PAD: u32 = 7;
}

/// A sparse-attention layer's per-row arrays in a pass table, and what the host keeps to
/// gather the rows' selections.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct AttnAt {
    /// RoPE positions, KV targets, the raw keys' positions (where they are stored), the
    /// indexer's positions (entries).
    pub rope: Arr,
    pub targets: Arr,
    pub xpos: Arr,
    pub epos: Arr,
    /// Groups a row's page tables cover ([`super::Qwen4CudaExecutor::pass_widths`]), and
    /// blocks its KV table does.
    pub width: u32,
    pub kv_width: u32,
    /// Words from one seat's page table to the next's ([`super::seats`]).
    pub table_stride: u32,
    /// The resident page tables `[seats, table_stride]`: where the raw keys of a logical
    /// page lie, and (the drafter's from its second word) where the compressed key of each
    /// group does.
    pub tx: u64,
    pub ts: u64,
    /// `[rows]`: each row's slot, its row of `tx`, `ts` and `kv`.
    pub row_table: Arr,
    /// The drafter's compression: the closing rows' raw keys into the staging, its tables
    /// (overlapping, a word apart) and each close's of them, its positions, the keys out
    /// of it.
    pub stage_in: ItemsAt,
    pub stage_out: ItemsAt,
    pub ctab: Arr,
    pub close_table: Arr,
    pub cpos: Arr,
    pub close: usize,
    /// A key at entry `x` is at position `x + key_off`.
    pub key_off: u32,
    /// The resident KV tables `[seats, kv_stride]`, and the rows' lists as pages.
    pub kv: u64,
    pub kv_stride: u32,
    pub list: Option<ListAt>,
}

/// The rows' lists as pages in a pass table: the page size, where each row's pages
/// start in [`B::Pg`] (which each layer writes from its selection), each row's last
/// page's positions; in the fast profile, the rest of the FA2 pass over them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ListAt {
    pub page_size: u32,
    pub indptr: Arr,
    pub last_page_len: Arr,
    pub fa2: Option<Fa2ListAt>,
}

/// The fast attention's FA2 pass (a `PaddedPass`, one request a row, whose page arrays
/// are the [`ListAt`]'s): its reservation, the first row its merge writes, its arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fa2ListAt {
    pub caps: PassCaps,
    pub out_row: u32,
    pub q_indptr: Arr,
    pub request_indices: Arr,
    pub qo_tile_indices: Arr,
    pub kv_tile_indices: Arr,
    pub o_indptr: Arr,
    pub merge_indptr: Arr,
    /// The work-item count, then the KV chunk size.
    pub counts: Arr,
    /// Whether the pass may share identical chunks across rows ([`ListAttnArgs::shared`]).
    pub shared: bool,
}

/// A target pass's arrays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct TargetAt {
    pub rows: usize,
    pub tokens: Arr,
    pub contexts: Arr,
    /// The serial recurrence's runs, and their staged positions.
    pub seqs: Arr,
    pub runs: usize,
    pub rec_staged: usize,
    /// The chunked rows' pieces for the chunked forward.
    pub pieces: Arr,
    pub piece_count: usize,
    pub window: Arr,
    pub staged: usize,
    pub stage_conv: ItemsAt,
    pub stage_ab: ItemsAt,
    pub post_conv: ItemsAt,
    pub post_ab: ItemsAt,
    pub o_rows: ItemsAt,
    pub ng_window: Arr,
    pub ng_stage: ItemsAt,
    pub ng_post: ItemsAt,
    pub ident: Arr,
    pub attn: AttnAt,
    /// The drafts copied into the table's tokens and contexts, and the table's words.
    pub lanes: ItemsAt,
    pub words: usize,
}

/// A drafter pass's arrays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct DrafterAt {
    pub rows: usize,
    pub tokens: Arr,
    /// The drafts copied into the table's tokens, and the table's words.
    pub lanes: ItemsAt,
    pub words: usize,
    pub hidden: ItemsAt,
    pub ident: Arr,
    pub attn: AttnAt,
    pub kv_only: bool,
    /// The rows whose logits are drawn, into the head's input.
    pub head: ItemsAt,
}

/// A step's sampling arrays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct SampleAt {
    pub plain: Arr,
    pub targets: Arr,
    pub accept_rows: Arr,
    pub accept_target: Arr,
    pub accept_draft: Arr,
    pub accept_drafts: Arr,
    pub accepts: usize,
}

fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a count within the kernels' 32-bit range")
}

/// The identity map of `n` pairs (the exact profile places pair `i` at row `i`).
pub(super) fn ident(n: usize) -> Vec<i32> {
    (0..n)
        .map(|i| i32::try_from(i).expect("a pair index"))
        .collect()
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    /// Rows of the experts' activations for `rows` routed rows ([`m_pad_of`]).
    pub(super) fn m_pad(&self, rows: usize) -> usize {
        m_pad_of(&self.dims, self.fast, rows)
    }

    /// What the scratch's sizes depend on besides a pass's needs.
    pub(super) fn scratch_params(&self) -> ScratchParams {
        ScratchParams {
            fast: self.fast,
            parts_width: self.parts_width,
            grouped_workspace: self.dev.q4_grouped_workspace(),
            depth: self.cfg.draft_tokens as usize,
            sampleable_vocab_size: self.spec.sampleable_vocab_size as usize,
        }
    }

    /// Grows the scratch to what a pass of `n` needs: every buffer at its
    /// [`buffer_bytes`], within the configuration's bound ([`super::scratch`]).
    pub(super) fn reserve(&mut self, n: &Need) -> Result<()> {
        debug_assert!(
            n.within(&self.need_bound),
            "a pass's needs {n:?} past the configuration's bound {:?}",
            self.need_bound
        );
        let sizes = buffer_bytes(&self.dims, &self.scratch_params(), n);
        // A buffer that grows zeroes its old allocation, the status word's among them.
        if sizes
            .iter()
            .any(|&(b, bytes)| self.scratch.bufs[b as usize].a.bytes < bytes)
        {
            self.settle_status()?;
        }
        for (b, bytes) in sizes {
            if self.scratch.bufs[b as usize].ensure(&self.dev, bytes)? {
                self.scratch.generation += 1;
                if matches!(b, B::Ones | B::Sink) {
                    self.scratch.constants = false;
                }
            }
        }
        if !self.scratch.constants {
            let fill = |b: B, unit: &[u8]| -> Result<()> {
                let g = &self.scratch.bufs[b as usize];
                let bytes: Vec<u8> = unit.iter().copied().cycle().take(g.range().1).collect();
                // SAFETY: the whole buffer.
                unsafe { self.dev.upload(g.addr(), &bytes) }
            };
            fill(B::Ones, &0x3f80u16.to_le_bytes())?;
            fill(B::Sink, &f32::NEG_INFINITY.to_le_bytes())?;
            self.scratch.constants = true;
        }
        Ok(())
    }

    /// Uploads a pass's table into the next free part of the table ring [`B::Tb`], in
    /// stream order and without waiting for the device: a part is reused only after the
    /// ring wraps, which drains the device first (the first wrap growing the ring to its
    /// one size, which holds two of the largest step's tables).
    pub(super) fn upload_table(&mut self, w: &Words) -> Result<u64> {
        self.upload_words(&w.w)
    }

    /// [`Self::upload_table`] of bare words.
    pub(super) fn upload_words(&mut self, w: &[u32]) -> Result<u64> {
        debug_assert!(
            w.len() <= self.table_words_bound,
            "a table of {} words past the configuration's bound {}",
            w.len(),
            self.table_words_bound
        );
        let was = self.enter(Stage::Upload);
        let bytes = (w.len() * 4).next_multiple_of(TABLE_ALIGN).max(TABLE_ALIGN);
        let ring = &mut self.scratch.bufs[B::Tb as usize];
        let mut at = self.scratch.table_at;
        if at + bytes > ring.range().1 {
            self.dev.synchronize()?;
            ring.ensure_exact(&self.dev, self.ring_bytes)?;
            at = 0;
        }
        self.scratch.table_at = at + bytes;
        let addr = ring.addr() + at as u64;
        let n = w.len() * 4;
        if self.pinned_tables && self.ring_mirror.is_none() {
            self.ring_mirror = Some(HostAlloc::new(&self.dev, self.ring_bytes)?);
        }
        let mirror = self
            .ring_mirror
            .as_ref()
            .filter(|m| self.pinned_tables && at + n <= m.bytes);
        // SAFETY: any `u32`'s bytes may be read; the part (of the ring, and of its mirror
        // at the same offset) is the table's alone until the ring wraps, which drains the
        // device, so no copy still reads the mirror's part when it is rewritten.
        unsafe {
            let src = std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), n);
            match mirror {
                Some(m) => {
                    let part = m.ptr.add(at);
                    std::ptr::copy_nonoverlapping(src.as_ptr(), part, n);
                    self.dev.copy_from_host(addr, part, n)?;
                }
                None => self.dev.upload(addr, src)?,
            }
        }
        self.enter(was);
        Ok(addr)
    }

    pub(super) fn s(&self, b: B) -> u64 {
        self.scratch.a(b)
    }

    pub(super) fn status_addr(&self) -> u64 {
        self.s(B::Rb)
    }

    /// Words of `n` from the device at `addr`.
    /// Row `row` of the drafter head's logits.
    pub(super) fn drafter_logits(&self, row: usize) -> Result<Vec<f32>> {
        let vocab = self.dims.vocab as usize;
        let words = self.read_u32s(self.s(B::Ld) + (row * vocab * 4) as u64, vocab)?;
        Ok(words.into_iter().map(f32::from_bits).collect())
    }

    pub(super) fn read_u32s(&self, addr: u64, n: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u8; n * 4];
        // SAFETY: the caller's range of a live allocation.
        unsafe { self.dev.download(addr, &mut out)? };
        Ok(out
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    // ---- row copies ----

    /// One row-copy launch over up to [`COPY_GROUPS`] groups: each its items (in the
    /// table at `tb`) over its buffers (address, rows) of its width in words.
    pub(super) fn copy_groups(&self, tb: u64, groups: &[CopyGroupAt<'_>]) -> Result<()> {
        let mut p = CopyParams {
            status: self.status_addr(),
            ..CopyParams::default()
        };
        assert!(groups.len() <= COPY_GROUPS);
        for &(at, width, bufs) in groups {
            if at.items == 0 {
                continue;
            }
            p.group[p.groups as usize] = self.copy_group(tb, at, width, bufs);
            p.groups += 1;
        }
        if p.groups == 0 {
            return Ok(());
        }
        // SAFETY: every buffer holds `rows · width` words; the kernel bounds the items.
        unsafe { self.dev.copy_rows(&p) }
    }

    /// The copy group of `at`'s items over the buffers `bufs` (and the pad buffer) of
    /// `width`-word rows.
    fn copy_group(&self, tb: u64, at: &ItemsAt, width: usize, bufs: &[(u64, u64)]) -> CopyGroup {
        let a = |x: Arr| tb + 4 * x.at as u64;
        let mut g = CopyGroup {
            src_buf: a(at.src_buf),
            src_row: a(at.src_row),
            dst_buf: a(at.dst_buf),
            dst_row: a(at.dst_row),
            width: n32(width),
            items: n32(at.items),
            ..CopyGroup::default()
        };
        assert!(bufs.len() < COPY_BUFFERS);
        for (i, &(addr, rows)) in bufs.iter().enumerate() {
            g.buf[i] = addr;
            g.rows[i] = rows;
        }
        let pad = buf::PAD as usize;
        g.buf[pad] = self.s(B::Pad);
        g.rows[pad] = Self::rows_of(self.buf_bytes(B::Pad), width * 4);
        g
    }

    /// The drafts a pass's table names by lane, copied into it ([`super::plan::LANE`]).
    fn lane_copies(&self, it: &ItemsAt, tb: u64, words: usize) -> Result<()> {
        let bufs = [
            (self.s(B::Lanes), Self::rows_of(self.buf_bytes(B::Lanes), 4)),
            (tb, words as u64),
        ];
        self.copy_groups(tb, &[(it, 1, &bufs)])
    }

    fn rows_of(bytes: usize, row: usize) -> u64 {
        (bytes / row) as u64
    }

    /// The conv-width buffers at DeltaNet layer `dn`.
    pub(super) fn conv_bufs(&self, dn: usize) -> [(u64, u64); 6] {
        let cd4 = self.dims.conv_dim() as usize * 4;
        let off = dn * self.dims.layer_floats() * 4;
        let states = self.cfg.state_buffers as usize * self.slots.pools.image_stride;
        let live = self.slots.count() * self.slots.pools.image_stride;
        let tail = self.slots.tail_layer_rows() * cd4;
        [
            (
                self.slots.pools.states.addr + off as u64,
                Self::rows_of(states - off, cd4),
            ),
            (
                self.slots.live.addr + off as u64,
                Self::rows_of(live - off, cd4),
            ),
            (
                self.slots.tails[TAILS_CONV].data.addr + (dn * tail) as u64,
                self.slots.tail_layer_rows() as u64,
            ),
            (self.s(B::Conv), Self::rows_of(self.buf_bytes(B::Conv), cd4)),
            (self.s(B::NewF), Self::rows_of(self.buf_bytes(B::NewF), cd4)),
            (self.s(B::Zc), 3),
        ]
    }

    pub(super) fn ab_bufs(&self, dn: usize) -> [(u64, u64); 3] {
        let row = 2 * self.dims.v_heads as usize * 4;
        [
            (
                self.slots.tails[TAILS_AB].data.addr
                    + (dn * self.slots.tail_layer_rows() * row) as u64,
                self.slots.tail_layer_rows() as u64,
            ),
            (self.s(B::AbS), Self::rows_of(self.buf_bytes(B::AbS), row)),
            (self.s(B::AbN), Self::rows_of(self.buf_bytes(B::AbN), row)),
        ]
    }

    /// The n-gram-width buffers at injection `ni`.
    pub(super) fn ng_bufs(&self, ni: usize) -> [(u64, u64); 5] {
        let row = self.dims.sw() as usize * 4;
        let off = self.dims.ngram_offset() + ni * self.dims.ng_hist as usize * row;
        let states = self.cfg.state_buffers as usize * self.slots.pools.image_stride;
        let live = self.slots.count() * self.slots.pools.image_stride;
        let tail = self.slots.tail_layer_rows() * row;
        [
            (
                self.slots.pools.states.addr + off as u64,
                Self::rows_of(states - off, row),
            ),
            (
                self.slots.live.addr + off as u64,
                Self::rows_of(live - off, row),
            ),
            (
                self.slots.tails[TAILS_NG].data.addr + (ni * tail) as u64,
                self.slots.tail_layer_rows() as u64,
            ),
            (self.s(B::NgC), Self::rows_of(self.buf_bytes(B::NgC), row)),
            (self.s(B::Zn), u64::from(self.dims.ng_hist)),
        ]
    }

    pub(super) fn hid_bufs(&self) -> [(u64, u64); 5] {
        let row = self.dims.sw() as usize * 2;
        let (taps, tap_rows) = match self
            .slots
            .pools
            .kv
            .get(DRAFTER)
            .and_then(|p| p.planes.get(1))
        {
            Some(t) => (t.data.addr, u64::from(self.cfg.num_blocks)),
            None => (0, 0),
        };
        [
            (
                self.slots.hiddens.addr,
                Self::rows_of(self.slots.hiddens.bytes, row),
            ),
            (taps, tap_rows),
            (self.s(B::H), Self::rows_of(self.buf_bytes(B::H), row)),
            (self.s(B::Dh), Self::rows_of(self.buf_bytes(B::Dh), row)),
            (self.s(B::Dsrc), Self::rows_of(self.buf_bytes(B::Dsrc), row)),
        ]
    }

    fn x_bufs(&self) -> [(u64, u64); 3] {
        let row = self.dims.hidden as usize * 2;
        [
            (self.s(B::Xf), Self::rows_of(self.buf_bytes(B::Xf), row)),
            (self.s(B::Dxf), Self::rows_of(self.buf_bytes(B::Dxf), row)),
            (self.s(B::Hin), Self::rows_of(self.buf_bytes(B::Hin), row)),
        ]
    }

    fn buf_bytes(&self, b: B) -> usize {
        self.scratch.bufs[b as usize].range().1
    }

    // ---- the kernels' launches ----

    /// `rows` rows of `x` through `w` into `out`, BF16 rows or (`out_f32`) f32 rows: in the
    /// fast profile on the weight's GEMM form, a split of one rounded through the parts.
    fn linear(&self, x: u64, rows: usize, w: &Bf16W, out: u64, out_f32: bool) -> Result<()> {
        let mut p = LinearParams {
            x,
            w: w.w,
            out,
            rows: n32(rows),
            n: w.n,
            k: w.k,
            x_stride: w.k,
            out_stride: w.n,
            out_f32: u32::from(out_f32),
        };
        if !self.fast {
            // SAFETY: `rows` rows of `x` and of `out` at the weight's widths.
            return unsafe { self.dev.linear(&p, None) };
        }
        match bf16_form_in(&self.cfg.bf16_splits, w.n, w.k, out_f32) {
            GemmKind::Bf16Split(1) => {
                p.out = self.s(B::Parts);
                p.out_f32 = 1;
                let r = RoundParams {
                    x: p.out,
                    out,
                    rows: p.rows,
                    width: w.n,
                    x_stride: w.n,
                    out_stride: w.n,
                    out_f32: 0,
                    reserved: 0,
                };
                // SAFETY: `rows` rows of `x`, of the parts (`reserve`) and of `out`.
                unsafe {
                    self.dev.q4_gemm_bf16(&p, GemmKind::Bf16Split(1))?;
                    self.dev.round(&r)
                }
            }
            GemmKind::Bf16Split(_) => Err(CudaError::new(
                "a split projection's consumer reads its parts (`project`)",
            )),
            // SAFETY: `rows` rows of `x` and of `out` at the weight's widths.
            kind => unsafe { self.dev.q4_gemm_bf16(&p, kind) },
        }
    }

    /// The fast profile's GEMM form of `w`.
    fn kind_of(&self, w: &Bf16W) -> GemmKind {
        bf16_kind_in(&self.cfg.bf16_splits, w.n, w.k)
    }

    /// Where [`Self::project`] leaves `rows` rows of `w`'s product, given BF16 rows at
    /// `bf16`: there, or in the fast profile's split shapes the parts in [`B::Parts`].
    pub(super) fn out_of(&self, w: &Bf16W, bf16: u64, rows: usize) -> Out {
        match self.kind_of(w) {
            GemmKind::Bf16Split(splits) if self.fast && splits > 1 => Out::Parts {
                at: self.s(B::Parts),
                splits,
                rows: n32(rows),
            },
            _ => Out::Bf16(bf16),
        }
    }

    /// `rows` rows of `x` through `w`, where [`Self::out_of`] says.
    fn project(&self, x: u64, rows: usize, w: &Bf16W, bf16: u64) -> Result<Out> {
        let out = self.out_of(w, bf16, rows);
        let Out::Parts { at, splits, .. } = out else {
            self.linear(x, rows, w, bf16, false)?;
            return Ok(out);
        };
        let p = LinearParams {
            x,
            w: w.w,
            out: at,
            rows: n32(rows),
            n: w.n,
            k: w.k,
            x_stride: w.k,
            out_stride: w.n,
            out_f32: 1,
        };
        // SAFETY: `rows` rows of `x`; the parts hold `splits · rows · n` f32 (`reserve`).
        unsafe { self.dev.q4_gemm_bf16(&p, GemmKind::Bf16Split(splits))? };
        Ok(out)
    }

    /// The zero-centred norm of `rows` rows of `units` units of `n` at `x` into `out`
    /// (`n · units` a row each), the first `rotary` of each unit rotated at the row's
    /// position in `rope` when non-zero.
    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        x: u64,
        x_stride: u32,
        x_unit_stride: u32,
        w: u64,
        out: u64,
        rows: usize,
        units: u32,
        n: u32,
        rope: Option<u64>,
    ) -> Result<()> {
        let mut p = NormParams {
            x,
            weight: w,
            out,
            rows: n32(rows),
            units,
            n,
            x_stride,
            x_unit_stride,
            add_stride: n,
            out_stride: units * n,
            out_unit_stride: n,
            eps: self.dims.eps,
            ..NormParams::default()
        };
        if let Some(pos) = rope {
            p.rope_cos = self.weights.rope_cos;
            p.rope_sin = self.weights.rope_sin;
            p.positions = pos;
            p.rotary = self.dims.rotary;
        }
        // SAFETY: the caller's rows.
        unsafe { self.dev.norm(&p) }
    }

    fn embed(&self, tokens: u64, rows: usize, out: u64, out_stride: u32) -> Result<()> {
        let p = EmbedParams {
            tokens,
            table: self.weights.embed.w,
            out,
            status: self.status_addr(),
            rows: n32(rows),
            width: self.dims.hidden,
            vocab: self.dims.vocab,
            out_stride,
        };
        // SAFETY: `rows` tokens and output rows.
        unsafe { self.dev.embed(&p) }
    }

    /// `H ← bf16(H + bf16(y ⊙ β))` when `y` is given, then the streams' norm by `norm`
    /// into the mixer's normed streams.
    fn mix_in(&self, h: u64, y: Option<(Out, u64)>, norm: u64, rows: usize) -> Result<()> {
        let d = &self.dims;
        let mut p = MixInParams {
            h,
            norm,
            hn: self.s(B::Hn),
            rows: n32(rows),
            streams: d.streams,
            hidden: d.hidden,
            source: MIX_NONE,
            h_stride: d.sw(),
            hn_stride: d.sw(),
            eps: d.eps,
            ..MixInParams::default()
        };
        if let Some((y, beta)) = y {
            p.beta = beta;
            p.beta_stride = d.streams;
            match y {
                Out::Bf16(y) => {
                    p.y = y;
                    p.source = MIX_BF16;
                    p.y_stride = d.hidden;
                }
                Out::Parts { at, splits, rows } => {
                    p.y_parts = at;
                    p.source = MIX_PARTS;
                    p.splits = splits;
                    p.part_rows = rows;
                }
            }
        }
        // SAFETY: `rows` rows of each.
        unsafe { self.dev.q4_mix_in(&p) }
    }

    /// A mixer over the normed streams: its block input into `x`, its stream weights into
    /// `beta` (none for a final mixer). In the fast profile at up to [`MIXER_FUSED_ROWS`]
    /// rows the activations, the up projection and the block input are one launch
    /// ([`super::super::device::Qwen4Kernels::q4_mixer_up`]) where its shapes allow.
    fn mixer(&self, m: &MixerW, rows: usize, x: u64, beta: Option<u64>) -> Result<()> {
        let d = &self.dims;
        let width = m.rank + m.inject;
        let mut a = MixActParams {
            a: self.s(B::Ma),
            beta: if m.inject > 0 { beta.unwrap_or(0) } else { 0 },
            rows: n32(rows),
            rank: m.rank,
            inject: m.inject,
            streams: d.streams,
            x_stride: width,
            a_stride: m.rank,
            beta_stride: m.inject,
            ..MixActParams::default()
        };
        match self.project(self.s(B::Hn), rows, &m.down, self.s(B::Mx))? {
            Out::Bf16(x) => a.x = x,
            Out::Parts { at, splits, rows } => {
                a.parts = at;
                a.splits = splits;
                a.part_rows = rows;
            }
        }
        let o = MixOutParams {
            u: self.s(B::Mu),
            hn: self.s(B::Hn),
            x,
            rows: n32(rows),
            streams: d.streams,
            hidden: d.hidden,
            u_stride: d.sw(),
            hn_stride: d.sw(),
            x_stride: d.hidden,
        };
        let fused = MixerUpParams {
            act: MixActParams { a: 0, ..a },
            out: MixOutParams { u: 0, ..o },
            w: m.up.w,
        };
        if self.fast
            && rows <= MIXER_FUSED_ROWS
            && (m.up.n, m.up.k) == (d.sw(), m.rank)
            && mixer_up_grid(&fused).is_ok()
        {
            // SAFETY: `rows` rows of each; the up weight `[streams · hidden, rank]`.
            return unsafe { self.dev.q4_mixer_up(&fused) };
        }
        // SAFETY: `rows` rows of each.
        unsafe { self.dev.q4_mix_act(&a)? };
        self.linear(self.s(B::Ma), rows, &m.up, self.s(B::Mu), false)?;
        // SAFETY: `rows` rows of each.
        unsafe { self.dev.q4_mix_out(&o) }
    }

    /// The router's logits, `X`'s `rows` rows through `proj` into `route.logits`, and the
    /// router over them: in the fast profile at up to [`ROUTE_FUSED_ROWS`] rows one launch
    /// where the skinny GEMM takes the projection, else the projection then the router.
    #[allow(
        clippy::absurd_extreme_comparisons,
        reason = "the cap is measured and may be no rows"
    )]
    fn project_route(&self, proj: &Bf16W, rows: usize, route: &RouteParams) -> Result<()> {
        let p = LinearParams {
            x: self.s(B::X),
            w: proj.w,
            out: route.logits,
            rows: n32(rows),
            n: proj.n,
            k: proj.k,
            x_stride: proj.k,
            out_stride: proj.n,
            out_f32: 0,
        };
        if self.fast && rows > 0 && rows <= ROUTE_FUSED_ROWS {
            let kind = bf16_form_in(&self.cfg.bf16_splits, proj.n, proj.k, false);
            if kind == GemmKind::Bf16Out
                && bf16_route(kind, proj.n, proj.k, p.rows) == Bf16Route::Skinny
            {
                let fused = SkinnyRouteParams {
                    gemm: skinny_params(&p, kind),
                    route: *route,
                    done: self.done.addr,
                    reserved: 0,
                };
                // SAFETY: `rows` rows of `X`, of the logits and of the router's outputs
                // (`reserve`); `done` is the executor's own word.
                return unsafe { self.dev.q4_skinny_route(&fused) };
            }
        }
        self.linear(p.x, rows, proj, route.logits, false)?;
        // SAFETY: as above.
        unsafe { self.dev.q4_route(route) }
    }

    /// The mixture of experts over `rows` block inputs in `X`, its sum into the streams
    /// `h` weighted by `Bm`, then the next mixer's norm by `next` into `Hn`.
    fn moe(&self, w: &MoeW, rows: usize, h: u64, next: Option<u64>, ident: u64) -> Result<()> {
        let d = &self.dims;
        let (e, si, tk) = (d.experts, d.shared, d.top_k);
        let pw = w.proj.n;
        let pairs = n32(rows) * tk;
        let m_pad = n32(self.m_pad(rows));
        let status = self.status_addr();
        let proj = self.s(B::Proj);
        // Each pair's row: its own in order (exact), or its place in its expert's run (fast).
        let row_of = if self.fast { self.s(B::RowOf) } else { ident };
        let route = RouteParams {
            logits: proj,
            experts: self.s(B::Exp),
            weights: self.s(B::Ew),
            rows: n32(rows),
            num_experts: e,
            top_k: tk,
            logits_stride: pw,
            norm_topk: u32::from(d.norm_topk),
            reserved: 0,
        };
        self.project_route(&w.proj, rows, &route)?;
        // SAFETY: every buffer holds the pass's rows (`reserve`), the pairs `rows · top_k`
        // in rows below `m_pad`.
        unsafe {
            let placement = PermuteArgs {
                ends: self.s(B::Ends),
                row_of,
                experts: self.s(B::Exp),
                scratch: self.s(B::Place),
                rows: n32(rows),
                top_k: tk,
                m_pad,
            };
            let narrow_placement = self.fast && pairs <= 128;
            if self.fast && !narrow_placement {
                self.dev.q4_permute(&placement)?;
            }
            let gather = QuantGatherParams {
                x: self.s(B::X),
                row_of,
                codes: self.s(B::Codes),
                scales: self.s(B::Scales),
                status,
                rows: n32(rows),
                k: d.hidden,
                top_k: tk,
                x_stride: d.hidden,
                m_pad,
                reserved: 0,
            };
            // The down GEMM's arrays are written with the gate and up's, both in the
            // quantiser's launch, only when the gate and up's GEMM runs grouped; the
            // narrow GEMM reads the placement and needs none.
            let down = Some((&w.down, self.s(B::Ey)));
            let gate_up =
                self.expert_args(&w.gate_up, self.s(B::Gu), m_pad, pairs, down, false, true);
            let prepared = groups_prepared(gate_up.as_ref());
            match gate_up {
                Some(g) if prepared => {
                    if narrow_placement {
                        self.dev.q4_permute(&placement)?;
                    }
                    self.dev.q4_quant_gather_groups(&GatherGroupsParams {
                        gather,
                        groups: g.groups_params()?,
                    })?
                }
                _ if narrow_placement => self.dev.q4_permute_gather(&PermuteGatherParams {
                    gather,
                    experts: placement.experts,
                    ends: placement.ends,
                })?,
                _ => self.dev.q4_quant_gather(&gather)?,
            }
            self.experts(
                &w.gate_up,
                row_of,
                self.s(B::Gu),
                pairs,
                m_pad,
                down,
                false,
                prepared,
            )?;
            self.dev.q4_swiglu_quant(&SwigluQuantParams {
                gu: self.s(B::Gu),
                row_of,
                codes: self.s(B::Codes),
                scales: self.s(B::Scales),
                status,
                pairs,
                inter: d.inter,
                gu_stride: 2 * d.inter,
                m_pad,
            })?;
            self.experts(
                &w.down,
                row_of,
                self.s(B::Ey),
                pairs,
                m_pad,
                None,
                true,
                prepared,
            )?;
            self.dev.gate(&GateParams {
                a: proj + u64::from(e + si) * 2,
                g: proj + u64::from(e) * 2,
                out: self.s(B::Sh),
                rows: n32(rows),
                width: si,
                a_stride: pw,
                g_stride: pw,
                out_stride: si,
                unit: si,
                g_unit_stride: 0,
                kind: GATE_SWIGLU,
            })?;
        }
        self.linear(self.s(B::Sh), rows, &w.shared_down, self.s(B::Z), false)?;
        let f = MoeFinalizeParams {
            h,
            y: self.s(B::Ey),
            row_of,
            weights: self.s(B::Ew),
            z: self.s(B::Z),
            gate: proj + u64::from(e + 2 * si) * 2,
            beta: self.s(B::Bm),
            norm: next.unwrap_or(0),
            hn: if next.is_some() { self.s(B::Hn) } else { 0 },
            status,
            rows: n32(rows),
            streams: d.streams,
            hidden: d.hidden,
            top_k: tk,
            h_stride: d.sw(),
            y_stride: d.hidden,
            z_stride: d.hidden,
            gate_stride: pw,
            beta_stride: d.streams,
            hn_stride: d.sw(),
            m_pad,
            eps: d.eps,
        };
        // SAFETY: as above.
        unsafe { self.dev.q4_moe_finalize(&f) }
    }

    /// The fast profile's grouped expert GEMM of `w` into `out` over the placed rows, the
    /// gate and up's (`second` false, its arrays first in `Groups`, `then` the down's) or
    /// the down's (`second`, its arrays next); `None` in the exact profile. `written`
    /// when the experts' input quantiser's launch wrote both's arrays
    /// ([`groups_prepared`]); a grouped GEMM otherwise writes its own.
    #[allow(clippy::too_many_arguments)]
    fn expert_args(
        &self,
        w: &ExpertsW,
        out: u64,
        m_pad: u32,
        pairs: u32,
        then: Option<(&ExpertsW, u64)>,
        second: bool,
        written: bool,
    ) -> Option<ExpertGemmArgs> {
        if !self.fast {
            return None;
        }
        let e = self.dims.experts;
        let gemm_of = |w: &ExpertsW, out: u64| ExpertGemm {
            n: w.n,
            k: w.k,
            w: w.codes,
            w_scales: w.scales,
            a: self.s(B::Codes),
            a_scales: self.s(B::Scales),
            m_pad,
            out,
            out_stride: w.n,
        };
        let first = self.s(B::Groups);
        let next = first + GroupArrays { groups: e }.bytes().next_multiple_of(256) as u64;
        Some(ExpertGemmArgs {
            gemm: gemm_of(w, out),
            ends: self.s(B::Ends),
            num_experts: e,
            status: self.status_addr(),
            arrays: if second { next } else { first },
            workspace: self.s(B::Gws),
            then: then.map(|(w, out)| (gemm_of(w, out), next)),
            written,
            rows: pairs / self.dims.top_k.max(1),
            pairs,
        })
    }

    /// One expert GEMM over the pairs' rows of `Codes` (scales `Scales`) into `out`:
    /// pair by pair (exact), or grouped over the placement's expert runs (fast,
    /// [`Self::expert_args`], its arrays already `written` or written by its launch).
    ///
    /// # Safety
    ///
    /// `row_of` holds the step's `pairs` rows below `m_pad`, and `out` (and `then`'s)
    /// `m_pad` rows of the weight's `n`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn experts(
        &self,
        w: &ExpertsW,
        row_of: u64,
        out: u64,
        pairs: u32,
        m_pad: u32,
        then: Option<(&ExpertsW, u64)>,
        second: bool,
        written: bool,
    ) -> Result<()> {
        let e = self.dims.experts;
        if let Some(g) = self.expert_args(w, out, m_pad, pairs, then, second, written) {
            // SAFETY: the caller's rows; the arrays and workspace are the step's.
            return unsafe { self.dev.q4_expert_gemm(&g) };
        }
        // SAFETY: the caller's rows.
        unsafe {
            self.dev.q4_lin8_expert(&Lin8ExpertParams {
                a: self.s(B::Codes),
                a_scales: self.s(B::Scales),
                w: w.codes,
                w_scales: w.scales,
                row_of,
                experts: self.s(B::Exp),
                out,
                status: self.status_addr(),
                pairs,
                n: w.n,
                k: w.k,
                m_pad,
                out_stride: w.n,
                num_experts: e,
            })
        }
    }

    /// The n-gram injection `ni` over the pass's rows of `H`, staging and keeping its
    /// convolution's inputs.
    fn ngram(&self, w: &NgramW, ni: usize, at: &TargetAt, tb: u64) -> Result<()> {
        let d = &self.dims;
        let t = at.rows;
        let a = |x: Arr| tb + 4 * x.at as u64;
        let bufs = self.ng_bufs(ni);
        let sw = d.sw() as usize;
        self.copy_groups(tb, &[(&at.ng_stage, sw, &bufs)])?;
        let g = NgramGatherParams {
            tokens: a(at.tokens),
            context: a(at.contexts),
            table: w.table,
            multipliers: w.multipliers,
            sizes: w.sizes,
            offsets: w.offsets,
            out: self.s(B::NgE),
            status: self.status_addr(),
            table_rows: w.table_rows,
            rows: n32(t),
            ngram_size: d.ngram_size,
            heads_per_ngram: d.ng_heads_per,
            head_dim: d.ng_head_dim,
            out_stride: d.ng_width,
            reset_token: d.reset_token,
            scale: w.scale,
            reserved: 0,
        };
        // SAFETY: `t` tokens and contexts; the embedding rows of the reserve.
        unsafe { self.dev.q4_ngram_gather(&g)? };
        self.linear(self.s(B::NgE), t, &w.key, self.s(B::NgK), false)?;
        self.linear(self.s(B::NgE), t, &w.value, self.s(B::NgV), false)?;
        let taps = d.ng_taps;
        let gate = NgramGateParams {
            key: self.s(B::NgK),
            value: self.s(B::NgV),
            h: self.s(B::H),
            norm_key: w.norm_key,
            norm_query: w.norm_query,
            norm_conv: w.norm_conv,
            window: a(at.ng_window),
            g: self.s(B::NgG),
            conv: self.s(B::NgC),
            rows: n32(t),
            streams: d.streams,
            hidden: d.hidden,
            key_stride: d.sw(),
            value_stride: d.hidden,
            h_stride: d.sw(),
            g_stride: d.sw(),
            taps,
            dilation: d.ngram_size,
            eps: d.eps,
        };
        let inj = NgramInjectParams {
            conv: self.s(B::NgC),
            window: a(at.ng_window),
            conv_w: w.conv,
            g: self.s(B::NgG),
            h: self.s(B::H),
            rows: n32(t),
            width: d.sw(),
            taps,
            dilation: d.ngram_size,
            g_stride: d.sw(),
            h_stride: d.sw(),
        };
        // SAFETY: the staged rows hold every window's taps.
        unsafe {
            self.dev.q4_ngram_gate(&gate)?;
            self.dev.q4_ngram_inject(&inj)?;
        }
        self.copy_groups(tb, &[(&at.ng_post, sw, &bufs)])
    }

    /// One DeltaNet layer's staging, recurrence and keeping over the pass's runs; with
    /// `new`, the projections of its rows from `X` first, and its output into `Y`.
    pub(super) fn deltanet(
        &self,
        w: &DeltaNetW,
        dn: usize,
        at: &TargetAt,
        tb: u64,
        new: bool,
    ) -> Result<()> {
        let d = &self.dims;
        let (cd, vh, vdim) = (
            d.conv_dim() as usize,
            d.v_heads as usize,
            d.value_dim() as usize,
        );
        let a = |x: Arr| tb + 4 * x.at as u64;
        let t = at.rows;
        let proj = self.s(B::Proj);
        if new && t > 0 {
            self.linear(self.s(B::X), t, &w.proj, proj, false)?;
        }
        // The new rows are the projection's, read as BF16 where they lie (none without
        // `new`: no run then has new rows).
        let new_rows = if new { t as u64 } else { 0 };
        let rows = |at: &ItemsAt, width: usize, bufs: &[(u64, u64)], half: u32, off: usize| {
            let mut g = self.copy_group(tb, at, width, bufs);
            g.buf[half as usize] = proj + (off * 2) as u64;
            g.rows[half as usize] = new_rows;
            (g, half)
        };
        let (conv, ab) = (self.conv_bufs(dn), self.ab_bufs(dn));
        let dn_rows = |(g, half): (CopyGroup, u32), staged: u32| DnRows {
            g,
            half,
            stride: w.proj.n,
            staged,
            reserved: 0,
        };
        let dn_in = DnInParams {
            prep: DnPrepParams {
                conv_in: 0,
                window: a(at.window),
                ab: 0,
                conv_w: w.conv,
                exp_a_log: w.exp_a_log,
                dt_bias: w.dt_bias,
                q: self.s(B::Dq),
                k: self.s(B::Dk),
                v: self.s(B::Dv),
                beta: self.s(B::Dbeta),
                alpha: self.s(B::Dalpha),
                positions: n32(at.staged),
                k_heads: d.k_heads,
                v_heads: d.v_heads,
                k_dim: d.k_dim,
                v_dim: d.v_dim,
                reserved: 0,
            },
            conv: dn_rows(rows(&at.stage_conv, cd, &conv, buf::C_NEW, 0), buf::C_CONV),
            ab: dn_rows(
                rows(&at.stage_ab, 2 * vh, &ab, buf::A_NEW, cd + vdim),
                buf::A_STAGED,
            ),
            status: self.status_addr(),
        };
        let rec = DnRecParams {
            seqs: a(at.seqs),
            q: self.s(B::Dq),
            k: self.s(B::Dk),
            v: self.s(B::Dv),
            beta: self.s(B::Dbeta),
            alpha: self.s(B::Dalpha),
            out: self.s(B::Do),
            state_offset: (dn * d.layer_floats() * 4 + 3 * cd * 4) as u64,
            seq_count: n32(at.runs),
            k_heads: d.k_heads,
            v_heads: d.v_heads,
            k_dim: d.k_dim,
            v_dim: d.v_dim,
            reserved: 0,
        };
        let mut out = DnOutParams {
            copy: CopyParams {
                status: self.status_addr(),
                ..CopyParams::default()
            },
            ..DnOutParams::default()
        };
        for (items, width, bufs) in [
            (&at.post_conv, cd, &conv[..]),
            (&at.post_ab, 2 * vh, &ab[..]),
        ] {
            if items.items > 0 {
                out.copy.group[out.copy.groups as usize] = self.copy_group(tb, items, width, bufs);
                out.copy.groups += 1;
            }
        }
        if new && t > 0 {
            out.norm = DnNormParams {
                o: self.s(B::Do),
                z: proj + (cd * 2) as u64,
                weight: w.norm,
                out: self.s(B::Nrm),
                rows: n32(t),
                v_heads: d.v_heads,
                v_dim: d.v_dim,
                z_stride: w.proj.n,
                eps: d.eps,
                reserved: 0,
            };
            out.o_rows = a(at.o_rows.src_row);
            out.o_count = Self::rows_of(self.buf_bytes(B::Do), vdim * 4);
        }
        let chunk = GdnChunkParams {
            pieces: a(at.pieces),
            q: rec.q,
            k: rec.k,
            v: rec.v,
            beta: rec.beta,
            alpha: rec.alpha,
            out: rec.out,
            state_offset: rec.state_offset,
            piece_count: n32(at.piece_count),
            ..GdnChunkParams::default()
        };
        // SAFETY: the staged arrays hold the pass's positions; every state address in the
        // sequences and pieces is a live image or a state buffer; the items name rows of
        // their buffers, which the kernels bound. Both forms of each profile's recurrence
        // compute the same bits, and the chunked forward's bits are the same at every
        // slice width. Each launch waits on the grid before it, so the copies after the
        // recurrence write the rows the step read only once it has run; the recurrence and
        // the chunked forward read the staged rows `dn_in` wrote and write disjoint output
        // rows and states, so on a side stream the recurrence waits only for `dn_in`, and
        // `dn_out` waits for both.
        unsafe {
            self.dev.q4_dn_in(&dn_in)?;
            let short = at.rec_staged <= DN_SHORT_RUN * at.runs;
            let side = self.cfg.dn_overlap && at.piece_count > 0 && at.runs > 0;
            let slice = slice_for(at.piece_count);
            if side {
                // Once forked, the main stream joins the side stream whatever fails
                // between, so no later launch on it runs unordered with the side's.
                self.dev.q4_fork()?;
                let ran = match self.dev.q4_dn_rec_side(&rec, short) {
                    Ok(()) => self.dev.q4_gdn_chunk(&chunk, slice),
                    Err(e) => Err(e),
                };
                let joined = self.dev.q4_join();
                ran?;
                joined?;
            } else {
                match (self.fast, short) {
                    (false, true) => self.dev.dn_rec_short(&rec)?,
                    (false, false) => self.dev.dn_rec(&rec)?,
                    (true, true) => self.dev.q4_dn_rec_short(&rec)?,
                    (true, false) => self.dev.q4_dn_rec(&rec)?,
                }
                if at.piece_count > 0 {
                    self.dev.q4_gdn_chunk(&chunk, slice)?;
                }
            }
            self.dev.q4_dn_out(&out)?;
        }
        if !new || t == 0 {
            return Ok(());
        }
        self.project(self.s(B::Nrm), t, &w.out, self.s(B::Y))
            .map(|_| ())
    }

    /// One sparse-attention layer of group `group` over `rows` block inputs in `X`: its
    /// KV and indexer keys written, then (unless `kv_only`) its output into `Y`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        w: &AttentionW,
        rows: usize,
        group: usize,
        layer: u32,
        at: &AttnAt,
        tb: u64,
        kv_only: bool,
    ) -> Result<()> {
        let d = &self.dims;
        let (nq, hd, kvw) = (d.q_heads, d.head_dim, d.kv_width());
        let (ih, idim, g) = (d.ix_heads, d.ix_dim, d.group);
        let qw = nq * hd;
        let pw = w.proj.n;
        let a = |x: Arr| tb + 4 * x.at as u64;
        let proj = self.s(B::Proj);
        let pool = &self.slots.pools.kv[group];
        let xplane = pool.planes[0].data.addr;
        let status = self.status_addr();
        self.linear(self.s(B::X), rows, &w.proj, proj, false)?;
        let koff = u64::from(2 * qw) * 2;
        let voff = u64::from(2 * qw + kvw) * 2;
        let ioff = u64::from(2 * qw + 2 * kvw) * 2;
        self.norm(
            proj + koff,
            pw,
            hd,
            w.k_norm,
            self.s(B::Kr),
            rows,
            d.kv_heads,
            hd,
            Some(a(at.rope)),
        )?;
        let kvp = KvWriteParams {
            k: self.s(B::Kr),
            v: proj + voff,
            pool: pool.data.addr,
            targets: a(at.targets),
            rows: n32(rows),
            width: kvw,
            k_stride: kvw,
            v_stride: pw,
            layer,
            layers: pool.layers,
            block_size: self.cfg.block_size,
            reserved: 0,
        };
        let key = |x: u64,
                   (tables, row_table): (u64, u64),
                   positions: u64,
                   n: usize,
                   layer,
                   layers,
                   stride| IndexKeyParams {
            raw: proj + ioff + u64::from(ih * idim) * 2,
            x,
            tables,
            row_table,
            positions,
            norm: w.index_k_norm,
            rope_cos: self.weights.rope_cos,
            rope_sin: self.weights.rope_sin,
            status,
            rows: n32(n),
            dim: idim,
            raw_stride: pw,
            table_stride: stride,
            layer,
            layers,
            block_size: g,
            group: g,
            rotary: d.rotary,
            eps: d.eps,
        };
        let tw = at.width;
        let raw = key(
            xplane,
            (at.tx, a(at.row_table)),
            a(at.xpos),
            rows,
            layer,
            pool.layers,
            at.table_stride,
        );
        // SAFETY: the pass's rows; the targets and pages are blocks the rows' slots alone
        // map.
        unsafe {
            self.dev.kv_write(&kvp)?;
            self.dev.q4_index_raw(&raw)?;
        }
        let row = (idim / 2) as usize;
        if at.close > 0 {
            // The drafter's groups close across pages: their raw keys are staged into a
            // page of their own, compressed there, and the key copied to its slot.
            let xb = [
                (xplane, Self::rows_of(pool.planes[0].data.bytes, row * 4)),
                (
                    self.s(B::Xst),
                    Self::rows_of(self.buf_bytes(B::Xst), row * 4),
                ),
            ];
            self.copy_groups(tb, &[(&at.stage_in, row, &xb)])?;
            let c = key(
                self.s(B::Xst),
                (a(at.ctab), a(at.close_table)),
                a(at.cpos),
                at.close,
                0,
                1,
                1,
            );
            // SAFETY: the staging holds the closing rows' pages.
            unsafe { self.dev.q4_index_compress(&c)? };
            self.copy_groups(tb, &[(&at.stage_out, row, &xb)])?;
        } else if at.key_off == 0 {
            // SAFETY: as the raw keys'.
            unsafe { self.dev.q4_index_compress(&raw)? };
        }
        if kv_only {
            return Ok(());
        }
        self.norm(
            proj,
            pw,
            2 * hd,
            w.q_norm,
            self.s(B::Q),
            rows,
            nq,
            hd,
            Some(a(at.rope)),
        )?;
        self.norm(
            proj + ioff,
            pw,
            idim,
            w.index_q_norm,
            self.s(B::Iq),
            rows,
            ih,
            idim,
            Some(a(at.rope)),
        )?;
        let score = IndexScoreParams {
            q: self.s(B::Iq),
            x: xplane,
            tables: at.ts,
            row_table: a(at.row_table),
            positions: a(at.epos),
            scores: self.s(B::Sc),
            status,
            rows: n32(rows),
            heads: ih,
            dim: idim,
            q_stride: ih * idim,
            table_stride: at.table_stride,
            layer,
            layers: pool.layers,
            block_size: g,
            group: g,
            score_stride: tw,
            // The model's `√dim`: rounded once from f64.
            #[allow(clippy::cast_possible_truncation)]
            root: f64::from(idim).sqrt() as f32,
            // A dense row is not scored: the selection takes all its groups unread.
            budget: d.budget,
        };
        let select = IndexSelectParams {
            scores: self.s(B::Sc),
            positions: a(at.epos),
            groups: self.s(B::Gr),
            counts: self.s(B::Cnt),
            status,
            rows: n32(rows),
            group: g,
            budget: d.budget,
            score_stride: tw,
            list_stride: d.list_stride(),
            reserved: 0,
        };
        // SAFETY: the pass's rows; scores and lists of the reserve's strides.
        unsafe {
            self.dev.q4_index_score(&score)?;
            self.dev.q4_index_select(&select)?;
        }
        self.attend(rows, group, layer, at, tb)?;
        let gp = GateParams {
            a: self.s(B::Ao),
            g: proj + u64::from(hd) * 2,
            out: self.s(B::Ag),
            rows: n32(rows),
            width: qw,
            a_stride: qw,
            g_stride: pw,
            out_stride: qw,
            unit: hd,
            g_unit_stride: 2 * hd,
            kind: GATE_SIGMOID,
        };
        // SAFETY: `rows` rows of each.
        unsafe { self.dev.gate(&gp)? };
        self.project(self.s(B::Ag), rows, &w.o, self.s(B::Y))
            .map(|_| ())
    }

    /// The attention core of every row over its list: the selection's pages written into
    /// the pass's lists, then FA2 (fast) or the exact core over them.
    fn attend(&self, rows: usize, group: usize, layer: u32, at: &AttnAt, tb: u64) -> Result<()> {
        let d = &self.dims;
        let l = at
            .list
            .as_ref()
            .ok_or_else(|| CudaError::new("an attention pass without its lists"))?;
        let a = |x: Arr| tb + 4 * x.at as u64;
        let pool = &self.slots.pools.kv[group];
        let bs = self.cfg.block_size;
        let pages = ListPagesArgs {
            groups: self.s(B::Gr),
            counts: self.s(B::Cnt),
            positions: a(at.epos),
            tables: at.kv,
            row_table: a(at.row_table),
            indptr: a(l.indptr),
            indices: self.s(B::Pg),
            rows: n32(rows),
            list_stride: d.list_stride(),
            table_stride: at.kv_stride,
            group: d.group,
            key_off: at.key_off,
            page_size: l.page_size,
            block_size: bs,
            layers: pool.layers,
            status: self.status_addr(),
        };
        let view_layer = list_layer(
            pool.data.addr,
            layer,
            bs,
            l.page_size,
            d.kv_width(),
            d.kv_heads,
            self.s(B::Sink),
        );
        // SAFETY: the table holds the rows' lists, the selection the rows' groups.
        unsafe { self.dev.q4_list_pages(&pages)? };
        let Some(f) = &l.fa2 else {
            let p = PagesAttnArgs {
                q: self.s(B::Q),
                o: self.s(B::Ao),
                layer: view_layer,
                indptr: a(l.indptr),
                indices: self.s(B::Pg),
                last_page_len: a(l.last_page_len),
                status: self.status_addr(),
                rows: n32(rows),
                q_heads: d.q_heads,
                head_dim: d.head_dim,
                list_cap: d.list_cap(),
                scale: d.scale,
                pool_rows: pool_rows(pool.data.addr, pool.data.bytes, &view_layer, d.kv_width()),
                gather: Gather {
                    pool: self.s(B::Scr),
                    scores: self.s(B::Asc),
                    table: self.s(B::Tl),
                    rows: n32(self.gather_rows()),
                    table_bytes: self.buf_bytes(B::Tl),
                },
            };
            // SAFETY: the pages lie in the pool; the gather is this attention's scratch.
            return unsafe { self.dev.q4_attend_pages(&p) };
        };
        let view = PlanView {
            shape: f.caps.shape,
            out_row: f.out_row,
            q_indptr: a(f.q_indptr),
            indices: self.s(B::Pg),
            indptr: a(l.indptr),
            last_page_len: a(l.last_page_len),
            request_indices: a(f.request_indices),
            qo_tile_indices: a(f.qo_tile_indices),
            kv_tile_indices: a(f.kv_tile_indices),
            o_indptr: a(f.o_indptr),
            merge_indptr: a(f.merge_indptr),
            work_items: a(f.counts),
            kv_chunk_size: a(f.counts) + 4,
        };
        let partial_rows = self.buf_bytes(B::PartS) / (d.q_heads as usize * 4);
        let args = ListAttnArgs {
            fa2: Fa2Args {
                view,
                layer: view_layer,
                num_qo_heads: d.q_heads,
                q: self.s(B::Q),
                o: self.s(B::Ao),
                partials: Partials {
                    v: self.s(B::PartV),
                    s: self.s(B::PartS),
                    rows: n32(partial_rows),
                    heads: d.q_heads,
                },
                scale: d.scale,
            },
            head_dim: d.head_dim,
            shared: f.shared,
        };
        // SAFETY: the table holds the pass's plan over these rows' lists; the pool
        // covers every listed block.
        unsafe { self.dev.q4_fa2(&args) }
    }

    /// Rows the exact attention's interim gather takes at once: as many as its pool,
    /// scores and table hold.
    fn gather_rows(&self) -> usize {
        let d = &self.dims;
        let lcap = d.list_cap() as usize;
        let scr = self.buf_bytes(B::Scr) / (2 * lcap * d.kv_width() as usize * 2);
        let asc = self.buf_bytes(B::Asc) / (d.q_heads as usize * lcap * 4);
        let mut rows = scr.min(asc);
        while rows > 0 && late_words(rows, lcap) * 4 > self.buf_bytes(B::Tl) {
            rows -= 1;
        }
        rows
    }

    /// A slot's block table in `group`: the pad slot's maps every position to the pad
    /// block.
    fn table_of(&self, slot: Slot, group: usize) -> Vec<u32> {
        if slot == self.pad_slot() {
            let pads = pad_blocks(self.cfg.block_size, self.cfg.draft_tokens);
            (0..n32(self.slots.tables[0][group].len()))
                .map(|j| {
                    if j < pads {
                        self.pad_block(j)
                    } else {
                        NULL_BLOCK
                    }
                })
                .collect()
        } else {
            self.slots.tables[slot as usize][group].clone()
        }
    }

    /// Blocks a row's KV table holds: every position a list can name, past the drafter's
    /// shift.
    /// Blocks the KV table of a row whose page tables cover `width` groups holds: every
    /// position a list can name, past the drafter's shift.
    pub(super) fn kv_table_width(&self, width: u32) -> u32 {
        (width * self.dims.group + 1).div_ceil(self.cfg.block_size)
    }

    /// The page tables' and KV tables' widths of a pass whose rows' positions are at most
    /// `last`: a decode rung's `fixed` groups (its step's [`Self::rung_width`]), else
    /// every group to `last`'s.
    pub(super) fn pass_widths(&self, last: Option<u32>, fixed: Option<u32>) -> (u32, u32) {
        let full = self.dims.table_width();
        let width =
            fixed.unwrap_or_else(|| last.map_or(full, |p| (p / self.dims.group + 1).min(full)));
        debug_assert!(
            last.is_none_or(|p| p / self.dims.group < width),
            "a row past its pass's tables"
        );
        (width, self.kv_table_width(width))
    }

    /// The groups a decode rung's tables cover in a step whose positions are at most
    /// `last`: the least of the whole context halved up to [`RUNG_TABLE_WIDTHS`]` - 1`
    /// times that holds `last`'s group. Each width a rung meets is captured once.
    pub(super) fn rung_width(&self, last: u32) -> u32 {
        let need = last / self.dims.group + 1;
        let mut width = self.dims.table_width();
        for _ in 1..RUNG_TABLE_WIDTHS {
            if width / 2 < need {
                break;
            }
            width /= 2;
        }
        width
    }

    /// A slot's first `kv_width` KV blocks in `group`, `-1` where none is mapped.
    pub(super) fn kv_table(&self, slot: Slot, group: usize, kv_width: u32) -> Vec<i32> {
        let t = &self.table_of(slot, group);
        (0..kv_width as usize)
            .map(|j| match t.get(j) {
                Some(&b) if b != NULL_BLOCK => i32::try_from(b).expect("a block id"),
                _ => -1,
            })
            .collect()
    }

    /// The target over a pass's rows: from the tokens' embedding through every layer to
    /// the final mixer, the streams before it left in `H`, its output in `Xf`.
    pub(super) fn target_forward(&self, at: &TargetAt, tb: u64) -> Result<()> {
        let d = self.dims.clone();
        let t = at.rows;
        let a = |x: Arr| tb + 4 * x.at as u64;
        let h = self.s(B::H);
        self.lane_copies(&at.lanes, tb, at.words)?;
        for s in 0..d.streams {
            self.embed(a(at.tokens), t, h + u64::from(s * d.hidden) * 2, d.sw())?;
        }
        let layers = &self.weights.layers;
        let (mut dn, mut ai, mut ni) = (0usize, 0u32, 0usize);
        let mut normed = false;
        for (l, lw) in layers.iter().enumerate() {
            if let Some(ng) = &lw.ngram {
                self.ngram(ng, ni, at, tb)?;
                ni += 1;
                normed = false;
            }
            if !normed {
                self.mix_in(h, None, lw.attn_mixer.norm, t)?;
            }
            self.mixer(&lw.attn_mixer, t, self.s(B::X), Some(self.s(B::Ba)))?;
            match &lw.block {
                BlockW::DeltaNet(w) => {
                    self.deltanet(w, dn, at, tb, true)?;
                    dn += 1;
                }
                BlockW::Attention(w) => {
                    self.attention(w, t, TARGET, ai, &at.attn, tb, false)?;
                    ai += 1;
                }
            }
            let y = self.out_of(block_out(&lw.block), self.s(B::Y), t);
            self.mix_in(h, Some((y, self.s(B::Ba))), lw.mlp_mixer.norm, t)?;
            self.mixer(&lw.mlp_mixer, t, self.s(B::X), Some(self.s(B::Bm)))?;
            let next = match layers.get(l + 1) {
                Some(n) if n.ngram.is_some() => None,
                Some(n) => Some(n.attn_mixer.norm),
                None => Some(self.weights.final_mixer.norm),
            };
            self.moe(&lw.moe, t, h, next, a(at.ident))?;
            normed = next.is_some();
        }
        self.mixer(&self.weights.final_mixer, t, self.s(B::Xf), None)
    }

    /// The fold alone over every DeltaNet layer and injection (a state save).
    pub(super) fn fold_program(&self, at: &TargetAt, tb: u64) -> Result<()> {
        let (mut dn, mut ni) = (0, 0);
        let sw = self.dims.sw() as usize;
        for lw in &self.weights.layers {
            if lw.ngram.is_some() {
                let bufs = self.ng_bufs(ni);
                self.copy_groups(tb, &[(&at.ng_stage, sw, &bufs)])?;
                self.copy_groups(tb, &[(&at.ng_post, sw, &bufs)])?;
                ni += 1;
            }
            if let BlockW::DeltaNet(w) = &lw.block {
                self.deltanet(w, dn, at, tb, false)?;
                dn += 1;
            }
        }
        Ok(())
    }

    /// The drafter's layer over a pass's rows: each row's token and its input streams (in
    /// `Dsrc` once the pass's copies ran), its KV and indexer keys written; unless
    /// `kv_only`, its streams after the layer left in `Dh` and the logits of its head rows
    /// in `Ld`.
    pub(super) fn drafter_forward(&self, at: &DrafterAt, tb: u64) -> Result<()> {
        let d = self.dims.clone();
        let m = self
            .weights
            .mtp
            .as_ref()
            .expect("drafting loads the drafter");
        let r = at.rows;
        let a = |x: Arr| tb + 4 * x.at as u64;
        let sw = d.sw() as usize;
        self.lane_copies(&at.lanes, tb, at.words)?;
        self.copy_groups(tb, &[(&at.hidden, sw / 2, &self.hid_bufs())])?;
        self.embed(a(at.tokens), r, self.s(B::De), d.hidden)?;
        self.norm(
            self.s(B::De),
            d.hidden,
            d.hidden,
            m.pre_fc_norm_embedding,
            self.s(B::Den),
            r,
            1,
            d.hidden,
            None,
        )?;
        self.linear(self.s(B::Den), r, &m.fc_embedding, self.s(B::De1), false)?;
        self.norm(
            self.s(B::Dsrc),
            d.sw(),
            d.sw(),
            m.pre_fc_norm_hidden,
            self.s(B::Dhn),
            r,
            1,
            d.sw(),
            None,
        )?;
        let dh = self.s(B::Dh);
        self.linear(
            self.s(B::Dhn),
            r * d.streams as usize,
            &m.fc_hidden,
            dh,
            false,
        )?;
        let lw: &LayerW = &m.layer;
        self.mix_in(
            dh,
            Some((Out::Bf16(self.s(B::De1)), self.s(B::Ones))),
            lw.attn_mixer.norm,
            r,
        )?;
        self.mixer(&lw.attn_mixer, r, self.s(B::X), Some(self.s(B::Ba)))?;
        let BlockW::Attention(w) = &lw.block else {
            return Err(CudaError::new("the MTP layer is no attention layer"));
        };
        self.attention(w, r, DRAFTER, 0, &at.attn, tb, at.kv_only)?;
        if at.kv_only {
            return Ok(());
        }
        let y = self.out_of(&w.o, self.s(B::Y), r);
        self.mix_in(dh, Some((y, self.s(B::Ba))), lw.mlp_mixer.norm, r)?;
        self.mixer(&lw.mlp_mixer, r, self.s(B::X), Some(self.s(B::Bm)))?;
        self.moe(&lw.moe, r, dh, Some(m.final_mixer.norm), a(at.ident))?;
        self.mixer(&m.final_mixer, r, self.s(B::Dxf), None)?;
        if at.head.items > 0 {
            let held = self.scratch.bufs[B::Ld as usize].a.bytes;
            if at.head.items * d.vocab as usize * 4 > held {
                return Err(CudaError::new(format!(
                    "the drafter's {} head rows past its logits' {held} bytes",
                    at.head.items
                )));
            }
            self.copy_groups(tb, &[(&at.head, (d.hidden / 2) as usize, &self.x_bufs())])?;
            self.linear(
                self.s(B::Hin),
                at.head.items,
                &self.weights.head,
                self.s(B::Ld),
                true,
            )?;
        }
        Ok(())
    }

    /// The head over the final-mixer rows `items` gathers into logit rows `row0 ..` of
    /// `Lt`.
    pub(super) fn target_head(&self, items: &ItemsAt, tb: u64, row0: u32) -> Result<()> {
        let hid = (self.dims.hidden / 2) as usize;
        self.copy_groups(tb, &[(items, hid, &self.x_bufs())])?;
        let out = self.s(B::Lt) + u64::from(row0) * u64::from(self.dims.vocab) * 4;
        self.linear(self.s(B::Hin), items.items, &self.weights.head, out, true)
    }

    /// One depth's proposals for every drafting row (`rows`, in the table, each with the
    /// drafted position and the parameters it is drawn with: the request's at the first
    /// depth, `sampling::propose`, greedy deeper) from the drafter's logits, into that
    /// depth's lanes and draft distributions.
    pub(super) fn draw_depth(
        &self,
        rows: Arr,
        drafting: usize,
        depth: usize,
        tb: u64,
    ) -> Result<()> {
        let ns = self.spec.sampleable_vocab_size as usize;
        let off = depth * drafting;
        let a = SampleArgs {
            logits: self.s(B::Ld),
            logits_stride: u64::from(self.dims.vocab),
            n: self.spec.sampleable_vocab_size,
            rows: tb + 4 * rows.at as u64,
            num_rows: n32(drafting),
            draw: Some(Stream::Sample),
            probs: self.s(B::Qd) + (off * ns * 8) as u64,
            tokens: self.s(B::Lanes) + (off * 4) as u64,
            status: self.status_addr(),
            work: self.s(B::Swork),
        };
        if drafting == 0 {
            return Ok(());
        }
        // SAFETY: the rows read logit rows the head wrote; the distributions and lanes
        // hold every depth's drafting rows.
        unsafe { self.dev.sample(&a) }
    }

    /// The plain draws and chain acceptance, into the read-back after its status word.
    pub(super) fn sample_step(&self, s: &SampleAt, tb: u64, drafting: usize) -> Result<()> {
        let a = |x: Arr| tb + 4 * x.at as u64;
        let ns = self.spec.sampleable_vocab_size;
        let k1 = self.cfg.draft_tokens + 1;
        let base = SampleArgs {
            logits: self.s(B::Lt),
            logits_stride: u64::from(self.dims.vocab),
            n: ns,
            rows: a(s.plain),
            num_rows: n32(s.plain.len),
            draw: Some(Stream::Sample),
            probs: self.s(B::Pplain),
            tokens: self.s(B::Rb) + 4,
            status: self.status_addr(),
            work: self.s(B::Swork),
        };
        // SAFETY: the rows read logit rows the head wrote; every output is the reserve's.
        unsafe {
            if s.plain.len > 0 {
                self.dev.sample(&base)?;
            }
            if s.accepts == 0 {
                return Ok(());
            }
            self.dev.sample(&SampleArgs {
                rows: a(s.targets),
                num_rows: n32(s.targets.len),
                draw: None,
                probs: self.s(B::Ptgt),
                tokens: 0,
                ..base
            })?;
            let out = self.s(B::Rb) + 4 + (s.plain.len * 4) as u64;
            self.dev.accept(&AcceptLaunch {
                target: self.s(B::Ptgt),
                n: ns,
                rows: a(s.accept_rows),
                target_row: a(s.accept_target),
                draft_row: a(s.accept_draft),
                draft_step: n32(drafting),
                num_drafts: a(s.accept_drafts),
                drafts: self.s(B::Lanes),
                stride: k1,
                scratch: self.s(B::Awork),
                out,
                counts: out + u64::from(n32(s.accepts) * k1) * 4,
                status: self.status_addr(),
                num_rows: n32(s.accepts),
            })
        }
    }

    /// The page table of `slot`'s group `group` over its first `width` pages: logical
    /// page `j` (positions `j · group ..`) to its page id, −1 where no block is mapped.
    pub(super) fn page_table(&self, slot: Slot, group: usize, width: u32) -> Vec<i32> {
        let g = self.dims.group;
        let bs = self.cfg.block_size;
        let per = bs / g;
        let t = &self.table_of(slot, group);
        (0..width)
            .map(|j| {
                let pos = j * g;
                match t.get((pos / bs) as usize) {
                    Some(&b) if b != NULL_BLOCK => {
                        i32::try_from(b * per + (pos % bs) / g).expect("a page id")
                    }
                    _ => -1,
                }
            })
            .collect()
    }
}

/// Words of the gather table for `chunk` rows of lists up to `lcap` positions.
fn late_words(chunk: usize, lcap: usize) -> usize {
    let items = chunk * lcap * 2;
    4 * (items + 4) + 2 * (chunk + 4) + 16
}

/// Whether the experts' input quantiser's launch writes the grouped arrays of the gate
/// and up's GEMM and the down's after it: only when the gate and up's runs grouped.
fn groups_prepared(gate_up: Option<&ExpertGemmArgs>) -> bool {
    gate_up.is_some_and(|g| g.route() == ExpertRoute::Grouped)
}

#[cfg(test)]
mod tests {
    use super::super::super::kernels::NARROW_ROWS;
    use super::*;

    /// A layer's gate and up GEMM (its arrays first, the down's next) and down GEMM, as
    /// [`Qwen4CudaExecutor::expert_args`] lays them out, over `rows` rows of 8 experts.
    fn layer(rows: u32, inter: u32) -> (ExpertGemmArgs, ExpertGemmArgs) {
        let (experts, hidden, m_pad) = (32, 2048, 4096);
        let first = 0x10_0000;
        let next = first
            + GroupArrays { groups: experts }
                .bytes()
                .next_multiple_of(256) as u64;
        let gemm = |n, k, out| ExpertGemm {
            n,
            k,
            w: 0x1000,
            w_scales: 0x2000,
            a: 0x3000,
            a_scales: 0x4000,
            m_pad,
            out,
            out_stride: n,
        };
        let (gate_up, down) = (gemm(2 * inter, hidden, 0x5000), gemm(hidden, inter, 0x6000));
        let args = |gemm, arrays, then| ExpertGemmArgs {
            gemm,
            ends: 0x7000,
            num_experts: experts,
            status: 0x8000,
            arrays,
            workspace: 0x9000,
            then,
            written: true,
            rows,
            pairs: rows * 8,
        };
        (
            args(gate_up, first, Some((down, next))),
            args(down, next, None),
        )
    }

    #[test]
    fn grouped_down_after_narrow_gate_up_writes_its_own_arrays() {
        // K 2048 takes the narrow GEMM; K 2176 (17 blocks) runs grouped.
        let (gate_up, mut down) = layer(2, 2176);
        assert_eq!(gate_up.route(), ExpertRoute::Narrow { slots: 16 });
        assert_eq!(down.route(), ExpertRoute::Grouped);
        assert!(!groups_prepared(Some(&gate_up)));
        down.written = groups_prepared(Some(&gate_up));
        // The down's launch writes its own arrays, where it reads them.
        let p = down.groups_params().unwrap();
        assert_eq!((p.gemms, p.gemm[0].arrays), (1, down.arrays));
    }

    #[test]
    fn grouped_gate_up_writes_both_arrays() {
        let (gate_up, down) = layer(NARROW_ROWS + 1, 2176);
        assert_eq!(gate_up.route(), ExpertRoute::Grouped);
        assert!(groups_prepared(Some(&gate_up)));
        let p = gate_up.groups_params().unwrap();
        assert_eq!((p.gemms, p.gemm[0].arrays), (2, gate_up.arrays));
        assert_eq!(p.gemm[1].arrays, down.arrays);
        // Narrow both, and the exact profile, prepare none.
        assert!(!groups_prepared(Some(&layer(2, 512).0)));
        assert!(!groups_prepared(None));
    }
}
