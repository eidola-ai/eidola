//! The launch sequence of a step over its uploaded table. Nothing in it reads back, so a
//! graph captures it whole.
//!
//! The rows' streams (`h`) are updated in place. A layer reads its normed rows from `a`
//! and leaves its output there; one launch ([`MuseCudaExecutor::join`]) then norms that
//! output, adds it to the streams and norms those for the next layer. The drafter, whose
//! layers stand between convolutions, adds their output from a second row buffer, `b`, in
//! the norm that reads the streams next.

use super::*;
use crate::cutlass::nvfp4::{Nvfp4Args, scale_bytes};
use crate::fa2::d128::PARTIAL_BYTES_PER_HEAD;
use crate::fa2::d256::Fa2Args;
use crate::fa2::plan::{AttnLayer, Partials, PlanView};
use crate::muse::abi::{
    AttnParams as OwnAttnParams, CapParams, GateParams, HeadsParams, Lin16Params, NormsParams,
    QuantParams,
};
use crate::muse::kernels::Launch;
use crate::muse::plan::{Arr, AttnAt, Fa2At, Layout};
use crate::muse::weights::{Bf16W, Fp4W, LayerW, Rope};
use crate::qwen::abi::{
    AttnParams, CopyGroup, CopyParams, EmbedParams, KvWriteParams, NormParams, WidenParams,
};
use crate::qwen_sampler::{SampleArgs, sample_work_bytes};
use crate::sampler::SampleRow;
use eidola_engine::sampling::Stream;

/// Rows a launch of the head takes at most: its logits and distributions are the
/// vocabulary a row.
pub(super) const HEAD_ROWS: u32 = 256;

/// What the scratch is sized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Caps {
    pub rows: usize,
    /// Rows whose logits a step takes.
    pub heads: usize,
    /// Draft blocks a step runs, and drafts a block.
    pub lanes: usize,
    pub width: usize,
    /// The fast profile's partial rows; 0 in the exact one.
    pub partial_rows: usize,
    /// The exact profile's keys a row may see; 0 in the fast one.
    pub keys: usize,
}

impl Caps {
    /// Rows the head reads in one pass, the target's or the drafter's.
    pub fn head_rows(&self) -> usize {
        self.heads.max(self.lanes * self.width)
    }
}

/// A step's working memory. Every address in it is fixed for the executor's life.
pub(super) struct Scratch {
    pub caps: Caps,
    /// `[rows, hidden]` BF16: the streams, and the two row buffers.
    pub h: u64,
    pub a: u64,
    pub b: u64,
    /// `[rows, qkvg]` BF16: the stacked projections.
    pub qkvg: u64,
    /// `[rows, query width]` and `[rows, kv width]` BF16.
    pub q: u64,
    pub k: u64,
    /// `[rows, query width]` BF16: the attention's output.
    pub y: u64,
    /// The MLP's quantised inputs, and its stacked gate and up rows, BF16.
    pub codes: u64,
    pub scales: u64,
    pub gate_up: u64,
    /// `[heads, hidden]` BF16.
    pub head_in: u64,
    /// A head launch's logits, BF16 and f32, and distributions, f64.
    pub logits: u64,
    pub wide: u64,
    pub probs: u64,
    pub sample_work: u64,
    pub part_v: u64,
    pub part_s: u64,
    pub scores: u64,
    /// The status word, a token a head row, then the drafts.
    pub readback: u64,
    pub draft: Option<DraftScratch>,
    held: Vec<Alloc>,
    /// Every query head's sink, `-inf`: the model has none.
    sink: Option<Alloc>,
}

impl Scratch {
    /// For `n` ids that may be emitted.
    pub fn new<D: MuseDevice>(
        dev: &D,
        d: &Dims,
        drafter: Option<&DraftDims>,
        n: u32,
        caps: Caps,
    ) -> Result<Scratch> {
        let mut held = Vec::new();
        let mut scratch = Self::lay(
            &mut |bytes| {
                let a = Alloc::new(dev, bytes)?;
                let at = a.addr;
                held.push(a);
                Ok(at)
            },
            d,
            drafter,
            n,
            caps,
        )?;
        scratch.held = held;
        let heads = Self::widest_heads(d, drafter);
        let sink = Alloc::new(dev, heads * 4)?;
        let none: Vec<u8> = (0..heads)
            .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
            .collect();
        // SAFETY: the allocation above, of as many bytes.
        unsafe { dev.upload(sink.addr, &none)? };
        scratch.sink = Some(sink);
        Ok(scratch)
    }

    /// The bytes [`Self::new`] allocates for a step's rows, and the sinks'.
    pub fn bytes(d: &Dims, drafter: Option<&DraftDims>, n: u32, caps: Caps) -> Result<u64> {
        let mut sum = Self::widest_heads(d, drafter) as u64 * 4;
        Self::lay(
            &mut |bytes| {
                sum += bytes.max(8) as u64;
                Ok(0)
            },
            d,
            drafter,
            n,
            caps,
        )?;
        Ok(sum)
    }

    fn widest_heads(d: &Dims, drafter: Option<&DraftDims>) -> usize {
        d.q_heads.max(drafter.map_or(0, |d| d.q_heads)) as usize
    }

    /// Each buffer where `get` puts it, holding nothing.
    fn lay(
        get: &mut dyn FnMut(usize) -> Result<u64>,
        d: &Dims,
        drafter: Option<&DraftDims>,
        n: u32,
        caps: Caps,
    ) -> Result<Scratch> {
        let of = |w: u32| w as usize;
        let t = caps.rows;
        // The drafter's rows run in the same buffers.
        let widest = |of_target: u32, of_drafter: fn(&DraftDims) -> u32| {
            of(of_target.max(drafter.map_or(0, of_drafter)))
        };
        let (hidden, vocab) = (of(d.hidden), of(d.vocab));
        let inner = widest(d.inner, |d| d.inner);
        let qw = widest(d.q_width(), |d| d.q_heads * HEAD_DIM);
        let kw = widest(d.kv_width(), |d| d.kv_heads * HEAD_DIM);
        let quantised = d.hidden.max(d.inner);
        let heads = (HEAD_ROWS as usize).min(caps.head_rows());
        let heads_wide = Self::widest_heads(d, drafter);
        let partials = caps.partial_rows * heads_wide;
        Ok(Scratch {
            caps,
            h: get(t * hidden * 2)?,
            a: get(t * hidden * 2)?,
            b: get(t * hidden * 2)?,
            qkvg: get(t * (2 * qw + 2 * kw) * 2)?,
            q: get(t * qw * 2)?,
            k: get(t * kw * 2)?,
            y: get(t * qw * 2)?,
            codes: get(t * of(quantised) / 2)?,
            scales: get(scale_bytes(n32(t), quantised))?,
            gate_up: get(t * 2 * inner * 2)?,
            head_in: get(caps.head_rows() * hidden * 2)?,
            logits: get(heads * vocab * 2)?,
            wide: get(heads * vocab * 4)?,
            probs: get(heads * of(n) * 8)?,
            sample_work: get(sample_work_bytes(heads))?,
            part_v: get(partials * (PARTIAL_BYTES_PER_HEAD - 4))?,
            part_s: get(partials * 4)?,
            scores: get(t * heads_wide * caps.keys * 4)?,
            readback: get((1 + caps.heads + caps.lanes * caps.width) * 4)?,
            draft: drafter
                .map(|d| DraftScratch::new(get, (d, n32(hidden)), t, (caps.lanes, caps.width)))
                .transpose()?,
            held: Vec::new(),
            sink: None,
        })
    }

    /// The address of the heads' sinks.
    pub fn sink(&self) -> u64 {
        self.sink.as_ref().map_or(0, |a| a.addr)
    }

    /// Everything a step's rows leave data in.
    pub fn ranges(&self) -> Vec<(u64, usize)> {
        self.held.iter().map(|a| (a.addr, a.bytes)).collect()
    }
}

/// How a launch of heads is normed: where its rows stand, the norm's weight and epsilon,
/// the factor after it (0: none), and the rotation, if any.
pub(super) struct HeadsOf {
    pub positions: Arr,
    pub weight: u64,
    pub eps: f32,
    pub scale: f32,
    pub rope: Option<Rope>,
}

/// What an attention is computed with: its query heads and softmax scale, the last
/// position each row sees (read in the exact profile), and whether the rows are draft
/// blocks.
pub(super) struct AttendOf {
    pub q_heads: u32,
    pub scale: f32,
    pub last: Arr,
    pub block: bool,
}

impl<D: MuseDevice> MuseCudaExecutor<D> {
    /// The address of an array of the table.
    pub(super) fn tw(&self, a: Arr) -> u64 {
        self.table.base() + a.at as u64 * 4
    }

    /// `out = norm(x · weight)`, after `x += add` where `add` is not null: rows of the
    /// model's width.
    pub(super) fn norm(
        &self,
        rows: u32,
        x: u64,
        add: u64,
        weight: u64,
        eps: f32,
        out: u64,
    ) -> Result<()> {
        let n = self.dims.hidden;
        let p = NormParams {
            x,
            add,
            weight,
            out,
            rows,
            units: 1,
            n,
            x_stride: n,
            add_stride: n,
            out_stride: n,
            eps,
            ..NormParams::default()
        };
        // SAFETY: rows of the scratch and a weight of the model's width.
        unsafe { self.dev.norm(&p) }
    }

    pub(super) fn bf16(&self, rows: u32, x: u64, w: &Bf16W, out: u64) -> Result<()> {
        let p = Lin16Params {
            x,
            w: w.addr,
            out,
            rows,
            n: w.n,
            k: w.k,
            alpha: w.alpha,
        };
        // SAFETY: `rows` rows of the weight's widths.
        unsafe { self.dev.bf16(&p) }
    }

    /// The layer output in `a` normed by `x_weight` and added to the streams, and those
    /// normed by `h_weight`: into `a`, or quantised for the product of `next`.
    fn join(&self, rows: u32, x_weight: u64, h_weight: u64, next: Option<&Fp4W>) -> Result<()> {
        let (s, d) = (&self.scratch, &self.dims);
        let mut p = NormsParams {
            x: s.a,
            x_weight,
            h: s.h,
            h_weight,
            out: s.a,
            x_eps: d.post_eps,
            h_eps: d.eps,
            rows,
            n: d.hidden,
            ..NormsParams::default()
        };
        if let Some(w) = next {
            p = NormsParams {
                out: 0,
                codes: s.codes,
                scales: s.scales,
                gain: w.gain,
                back: w.back,
                ..p
            };
        }
        // SAFETY: rows of the scratch and weights of the model's width.
        unsafe { self.dev.own(&Launch::Norms(&p)) }
    }

    /// The product of `w` over the quantised rows.
    fn fp4(&self, rows: u32, w: &Fp4W, out: u64) -> Result<()> {
        let s = &self.scratch;
        let p = Nvfp4Args {
            m: rows,
            n: w.n,
            k: w.k,
            x: s.codes,
            x_scales: s.scales,
            w: w.codes,
            w_scales: w.scales,
            out,
            alpha: w.alpha,
        };
        // SAFETY: `rows` quantised rows of the weight's width.
        unsafe { self.dev.fp4(&p) }
    }

    /// Row copies within one launch: the table's rows `src` of `from` onto its rows `dst`
    /// of `to`, each a buffer of the address and rows given, `width` words a row.
    pub(super) fn copy(
        &self,
        l: &Layout,
        (src, dst): (Arr, Arr),
        width: u32,
        from: (u64, usize),
        to: (u64, usize),
    ) -> Result<()> {
        let mut g = CopyGroup {
            src_buf: self.tw(l.zeros),
            src_row: self.tw(src),
            dst_buf: self.tw(l.ones),
            dst_row: self.tw(dst),
            width,
            items: n32(src.len),
            ..CopyGroup::default()
        };
        for (i, (addr, rows)) in [from, to].into_iter().enumerate() {
            g.buf[i] = addr;
            g.rows[i] = rows as u64;
        }
        let mut p = CopyParams {
            groups: 1,
            status: self.scratch.readback,
            ..CopyParams::default()
        };
        p.group[0] = g;
        // SAFETY: the buffers hold the rows given, and the kernel bounds every index by
        // them.
        unsafe { self.dev.copy_rows(&p) }
    }

    /// The heads at `x` (rows `stride` apart) normed, scaled and rotated into `out`.
    pub(super) fn heads(
        &self,
        rows: u32,
        (x, stride): (u64, u32),
        (out, heads): (u64, u32),
        of: &HeadsOf,
    ) -> Result<()> {
        let p = HeadsParams {
            x,
            out,
            weight: of.weight,
            cos: of.rope.map_or(0, |r| r.cos),
            sin: of.rope.map_or(0, |r| r.sin),
            positions: self.tw(of.positions),
            rows,
            heads,
            x_stride: stride,
            out_stride: heads * HEAD_DIM,
            eps: of.eps,
            scale: of.scale,
        };
        // SAFETY: rows of the scratch; the tables hold every position a row may have.
        unsafe { self.dev.own(&Launch::Heads(&p)) }
    }

    /// The whole step over the uploaded table.
    pub(super) fn program(&self, l: &Layout) -> Result<()> {
        let s = &self.scratch;
        if let Some(at) = &l.draft {
            self.draft(l, at)?;
        }
        self.target(l)?;
        let width = self.dims.hidden / 2;
        let rows = s.caps.rows;
        self.copy(
            l,
            (
                l.head,
                Arr {
                    len: l.head.len,
                    ..l.iota
                },
            ),
            width,
            (s.a, rows),
            (s.head_in, s.caps.head_rows()),
        )?;
        for first in (0..l.heads).step_by(HEAD_ROWS as usize) {
            let n = (l.heads - first).min(HEAD_ROWS);
            self.logits(first, n)?;
            let a = SampleArgs {
                logits: s.wide,
                logits_stride: u64::from(self.dims.vocab),
                n: self.spec.sampleable_vocab_size,
                rows: self.tw(l.draws) + u64::from(first) * size_of::<SampleRow>() as u64,
                num_rows: n,
                draw: Some(Stream::Sample),
                probs: s.probs,
                tokens: s.readback + 4 * (1 + u64::from(first)),
                status: s.readback,
                work: s.sample_work,
            };
            // SAFETY: the launch's logits, and scratch for as many rows.
            unsafe { self.dev.sample(&a)? };
        }
        if l.context.len > 0 {
            self.context(l)?;
        }
        Ok(())
    }

    /// The logits of `n` head rows from `first`, capped, as f32.
    pub(super) fn logits(&self, first: u32, n: u32) -> Result<()> {
        let (s, d) = (&self.scratch, &self.dims);
        let x = s.head_in + u64::from(first) * u64::from(d.hidden) * 2;
        self.bf16(n, x, &self.weights.head, s.logits)?;
        let cap = CapParams {
            logits: s.logits,
            multiplier: d.output_multiplier,
            cap: d.logit_cap,
            rows: n,
            n: d.vocab,
            stride: d.vocab,
            reserved: 0,
        };
        let widen = WidenParams {
            x: s.logits,
            out: s.wide,
            rows: n,
            width: d.vocab,
            x_stride: d.vocab,
            out_stride: d.vocab,
        };
        // SAFETY: a head launch's rows of the scratch.
        unsafe {
            self.dev.own(&Launch::Cap(&cap))?;
            self.dev.widen(&widen)
        }
    }

    /// The model over the step's rows: their normed last streams in `a`.
    fn target(&self, l: &Layout) -> Result<()> {
        let (s, d, w) = (&self.scratch, &self.dims, &self.weights);
        let embed = EmbedParams {
            tokens: self.tw(l.tokens),
            table: w.embed,
            out: s.a,
            status: s.readback,
            rows: l.rows,
            width: d.hidden,
            vocab: d.vocab,
            out_stride: d.hidden,
        };
        // SAFETY: a token a row; the scratch's rows.
        unsafe { self.dev.embed(&embed)? };
        self.norm(l.rows, s.a, 0, w.ones, d.eps, s.h)?;
        self.norm(l.rows, s.h, 0, w.layers[0].input_norm, d.eps, s.a)?;
        for (i, layer) in w.layers.iter().enumerate() {
            self.attention(l, i, layer)?;
            let (post, pre) = (layer.post_attention_norm, layer.pre_feedforward_norm);
            self.join(l.rows, post, pre, Some(&layer.gate_up))?;
            self.fp4(l.rows, &layer.gate_up, s.gate_up)?;
            self.swiglu(l.rows, &layer.down)?;
            self.fp4(l.rows, &layer.down, s.a)?;
            let next = w.layers.get(i + 1).map_or(w.norm, |l| l.input_norm);
            self.join(l.rows, layer.post_feedforward_norm, next, None)?;
            self.keep_stream(l, i)?;
        }
        Ok(())
    }

    /// The SwiGLU of the stacked gate and up rows, quantised for the product of `w`.
    fn swiglu(&self, rows: u32, w: &Fp4W) -> Result<()> {
        let (s, inner) = (&self.scratch, self.dims.inner);
        let p = QuantParams {
            x: s.gate_up + u64::from(inner) * 2,
            gate: s.gate_up,
            codes: s.codes,
            scales: s.scales,
            gain: w.gain,
            back: w.back,
            rows,
            k: inner,
            x_stride: 2 * inner,
            reserved: 0,
        };
        // SAFETY: rows of the scratch.
        unsafe { self.dev.own(&Launch::Quant(&p)) }
    }

    /// A layer's attention over the normed rows in `a`, back into `a`.
    fn attention(&self, l: &Layout, layer: usize, w: &LayerW) -> Result<()> {
        let (s, d) = (&self.scratch, &self.dims);
        let (group, index) = d.layer_kv[layer];
        let rope = (group == SLIDING).then_some(self.weights.rope);
        let (qw, kw, stride) = (d.q_width(), d.kv_width(), w.qkvg.n);
        let at = |cols: u32| s.qkvg + u64::from(cols) * 2;
        self.bf16(l.rows, s.a, &w.qkvg, s.qkvg)?;
        let of = |scale| HeadsOf {
            positions: l.positions,
            weight: 0,
            eps: d.eps,
            scale,
            rope,
        };
        let (q, k) = ((s.q, d.q_heads), (s.k, d.kv_heads));
        self.heads(l.rows, (at(0), stride), q, &of(d.qk_scale))?;
        self.heads(l.rows, (at(qw), stride), k, &of(0.0))?;
        self.kv_write(
            l.rows,
            l.groups[group].targets,
            (group, index),
            (at(qw + kw), stride),
        )?;
        let of = AttendOf {
            q_heads: d.q_heads,
            scale: d.scale,
            last: l.positions,
            block: false,
        };
        self.attend(l.rows, &of, &l.groups[group], (group, index))?;
        let gate = GateParams {
            a: s.y,
            g: at(qw + 2 * kw),
            out: s.q,
            rows: l.rows,
            width: qw,
            a_stride: qw,
            g_stride: stride,
            out_stride: qw,
            silu: 0,
        };
        // SAFETY: rows of the scratch.
        unsafe { self.dev.own(&Launch::Gate(&gate))? };
        self.bf16(l.rows, s.q, &w.o, s.a)
    }

    /// The rows' keys in `k`, and their values at `v` (rows a stride apart), into their
    /// entries of a group's layer.
    pub(super) fn kv_write(
        &self,
        rows: u32,
        targets: Arr,
        (group, index): (usize, u32),
        (v, v_stride): (u64, u32),
    ) -> Result<()> {
        let pool = &self.pools.kv[group];
        let width = self.geometry[group].kv_heads * HEAD_DIM;
        let p = KvWriteParams {
            k: self.scratch.k,
            v,
            pool: pool.data.addr,
            targets: self.tw(targets),
            rows,
            width,
            k_stride: width,
            v_stride,
            layer: index,
            layers: pool.layers,
            block_size: self.cfg.block_size,
            reserved: 0,
        };
        // SAFETY: every target is an entry of a block the pool holds.
        unsafe { self.dev.kv_write(&p) }
    }

    /// The attention of the queries in `q` over a group's layer, into `y`.
    pub(super) fn attend(
        &self,
        rows: u32,
        of: &AttendOf,
        at: &AttnAt,
        (group, index): (usize, u32),
    ) -> Result<()> {
        let (s, g) = (&self.scratch, &self.geometry[group]);
        let pool = &self.pools.kv[group];
        if self.dev.profile() == QwenProfile::Fast {
            return (at.fa2.iter()).try_for_each(|f| self.fa2(f, of, (group, index)));
        }
        let qw = of.q_heads * HEAD_DIM;
        let all = AttnParams {
            q: s.q,
            pool: pool.data.addr,
            tables: self.tw(at.tables),
            positions: self.tw(of.last),
            out: s.y,
            scores: s.scores,
            rows,
            q_heads: of.q_heads,
            kv_heads: g.kv_heads,
            head_dim: HEAD_DIM,
            q_stride: qw,
            q_head_stride: HEAD_DIM,
            out_stride: qw,
            table_stride: n32(at.tables.len) / rows.max(1),
            layer: index,
            layers: pool.layers,
            block_size: self.cfg.block_size,
            score_stride: n32(s.caps.keys),
            key_first: 0,
            scale: of.scale,
        };
        let first = self.tw(at.first);
        // SAFETY: a table row names every block the row's keys are in.
        unsafe { self.dev.own(&Launch::Attn(&OwnAttnParams { all, first })) }
    }

    fn fa2(&self, f: &Fa2At, of: &AttendOf, (group, index): (usize, u32)) -> Result<()> {
        let (s, g) = (&self.scratch, &self.geometry[group]);
        let pool = &self.pools.kv[group];
        let plane = self.cfg.block_size * g.kv_heads * HEAD_DIM;
        let page = (pool.layers * 2)
            .checked_mul(plane)
            .ok_or_else(|| CudaError::new("a page stride past 32 bits"))?;
        let k_base = pool.data.addr + u64::from(index) * 2 * u64::from(plane) * 2;
        let a = Fa2Args {
            view: PlanView {
                shape: f.caps.shape,
                out_row: f.out_row,
                q_indptr: self.tw(f.q_indptr),
                indices: self.tw(f.indices),
                indptr: self.tw(f.indptr),
                last_page_len: self.tw(f.last_page_len),
                request_indices: self.tw(f.request_indices),
                qo_tile_indices: self.tw(f.qo_tile_indices),
                kv_tile_indices: self.tw(f.kv_tile_indices),
                o_indptr: self.tw(f.o_indptr),
                merge_indptr: self.tw(f.merge_indptr),
                work_items: self.tw(f.counts),
                kv_chunk_size: self.tw(f.counts) + 4,
            },
            layer: AttnLayer {
                k_base,
                v_base: k_base + u64::from(plane) * 2,
                k_page_stride: page,
                v_page_stride: page,
                num_kv_heads: g.kv_heads,
                page_size: g.page_size,
                window_left: g.window_left(),
                sink: s.sink(),
            },
            num_qo_heads: of.q_heads,
            q: s.q,
            o: s.y,
            partials: Partials {
                v: s.part_v,
                s: s.part_s,
                rows: g.partial_rows,
                heads: of.q_heads,
            },
            scale: of.scale,
        };
        // SAFETY: the table holds the pass its reservation was made for; the pool covers
        // its pages.
        unsafe { self.dev.fa2(&a, of.block) }
    }
}
