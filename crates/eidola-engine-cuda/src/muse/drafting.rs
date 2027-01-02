//! The drafter's part of a step: before the target's pass, a block after each drafting
//! row's token, whose drafts become rows of that pass; after it, the context its rows'
//! streams give, which later blocks read.
//!
//! A block is always computed whole, all 16 of its rows, since its rows see one another: a
//! draft is then the same whatever width a step asks for. Its keys and values stand in the
//! drafter's group at the positions after the context. Where the sequence has a block
//! mapped there, that is where they go: the step writes those positions' context over them,
//! or the sequence does before it can read them, as with a rejected draft's. The rest go
//! to blocks of the lane's own past the group's ids.

use super::program::HEAD_ROWS;
use super::*;
use crate::muse::abi::{ConvParams, GateParams, PathParams, ScoresParams, TopParams};
use crate::muse::kernels::Launch;
use crate::muse::plan::{Arr, DraftAt, DraftPlan, Layout};
use crate::muse::weights::{Bf16W, ConvW, DraftLayerW, DraftW};
use crate::qwen::abi::EmbedParams;

/// The drafter's dimensions and constants.
#[derive(Clone, Debug)]
pub(super) struct DraftDims {
    pub inner: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub eps: f32,
    pub scale: f32,
    /// The target layers whose streams the context is made from.
    pub layers: Vec<usize>,
    pub taps: u32,
    /// Channels' groups of one convolution coefficient.
    pub groups: u32,
    pub rank: u32,
    pub mask: u32,
}

impl DraftDims {
    /// Coefficients a row's convolutions take.
    pub fn coefficients(&self) -> u32 {
        2 * self.taps * self.groups
    }

    pub fn of(d: &MuseDrafter, model: &MuseModel, emittable: u32) -> Result<DraftDims> {
        let (c, m) = (d.config(), model.config());
        let a = &c.attention;
        let of = |x: usize| narrow(x, "a drafter dimension");
        if c.block_size != BLOCK_ROWS as usize
            || c.top_k != TOP as usize
            || a.head_dim != HEAD_DIM as usize
            || c.hidden_size != m.hidden_size
            || c.vocab_size != m.vocab_size
            || a.window < c.block_size
        {
            return Err(refuse("the drafter's dimensions are not the kernels'"));
        }
        if c.target_layers.iter().any(|&l| l >= m.layers.len()) {
            return Err(refuse("the drafter reads a layer the model does not run"));
        }
        if emittable < TOP {
            return Err(refuse("fewer ids to emit than the drafter's candidates"));
        }
        Ok(DraftDims {
            inner: of(c.intermediate_size)?,
            q_heads: of(a.num_q_heads)?,
            kv_heads: of(a.num_kv_heads)?,
            eps: c.rms_norm_eps,
            scale: a.softmax_scale,
            layers: c.target_layers.clone(),
            taps: of(c.conv_taps)?,
            groups: of(c.hidden_size / c.conv_group)?,
            rank: of(c.selector_rank)?,
            mask: c.mask_token_id,
        })
    }
}

/// The drafter's own working memory; the rest it shares with the target's pass.
pub(super) struct DraftScratch {
    /// `[rows, layers · hidden]` BF16: the target's streams, one after another.
    pub streams: u64,
    /// `[block rows, coefficients]` and `[block rows, inner]` BF16.
    pub coefficients: u64,
    pub mlp: u64,
    /// `[drafts, 16]`: candidates and their logits; `[drafts, rank]` BF16; and
    /// `[drafts, 16, 16]` f32.
    pub ids: u64,
    pub values: u64,
    pub z: u64,
    pub scores: u64,
}

impl DraftScratch {
    /// For `rows` rows of the target's pass and `lanes` blocks of `width` drafts.
    pub fn new(
        get: &mut dyn FnMut(usize) -> Result<u64>,
        (d, hidden): (&DraftDims, u32),
        rows: usize,
        (lanes, width): (usize, usize),
    ) -> Result<DraftScratch> {
        let block = lanes * BLOCK_ROWS as usize;
        let (drafts, top) = (lanes * width, TOP as usize);
        Ok(DraftScratch {
            streams: get(rows * d.layers.len() * hidden as usize * 2)?,
            coefficients: get(block * d.coefficients() as usize * 2)?,
            mlp: get(block * d.inner as usize * 2)?,
            ids: get(drafts * top * 4)?,
            values: get(drafts * top * 4)?,
            z: get(drafts * d.rank as usize * 2)?,
            scores: get(drafts * top * top * 4)?,
        })
    }
}

impl<D: MuseDevice> MuseCudaExecutor<D> {
    fn drafter(&self) -> Result<(&DraftDims, &DraftW, &DraftScratch)> {
        match (&self.draft_dims, &self.weights.drafter, &self.scratch.draft) {
            (Some(d), Some(w), Some(s)) => Ok((d, w, s)),
            _ => Err(refuse("a drafting step without a drafter")),
        }
    }

    /// The blocks of the drafting rows, lane by lane, as the program runs them.
    pub(super) fn draft_plan(&self, rows: &[Row]) -> Option<DraftPlan> {
        let mask = self.draft_dims.as_ref()?.mask;
        let width = rows.iter().map(|r| r.drafts).max().filter(|&k| k > 0)?;
        let bs = self.cfg.block_size;
        let pool = &self.spec.kv_groups[DRAFTER];
        let fast = self.dev.profile() == QwenProfile::Fast;
        let mut p = DraftPlan {
            width,
            ..DraftPlan::default()
        };
        let mut row = 0;
        for r in rows {
            let n = n32(r.tokens.len());
            if r.drafts == 0 {
                row += n;
                continue;
            }
            let lane = n32(p.anchors.len());
            let (at, end) = (r.from, r.from + BLOCK_ROWS);
            // The blocks the step maps, then the lane's own.
            let mapped = (at + r.drafts) / bs + 1;
            let own = pool.num_blocks + 1 + lane * own_blocks(bs);
            let page = |j: u32| match j.checked_sub(mapped) {
                None => self.block(r.slot, DRAFTER, j * bs),
                Some(past) => own + past,
            };
            let first = pool.attention.first_visible(at);
            let table: Vec<u32> = (0..self.draft_table())
                .map(|j| match j {
                    j if j < first / bs || j * bs >= end => NULL_BLOCK,
                    j => page(j),
                })
                .collect();
            for (i, pos) in (0..).zip(at..end) {
                let token = if i == 0 { r.tokens[0] } else { mask };
                p.tokens.push(self.weights.drafted_from(token));
                p.positions.push(pos);
                if pos / bs < mapped {
                    self.writable(r.slot, DRAFTER, pos);
                }
                p.rows.targets.push(page(pos / bs) * bs + pos % bs);
                if fast {
                    let q = lane * BLOCK_ROWS + i;
                    let g = &self.geometry[DRAFTER];
                    p.rows.requests.push(g.request(q, 1, pos, end, page));
                } else {
                    p.last.push(end - 1);
                    p.rows.first.push(pool.attention.first_visible(pos));
                    p.rows.tables.extend(&table);
                }
            }
            p.anchors.push(r.tokens[0]);
            let params = r.sampling.as_ref().expect("a drafting row samples");
            p.paths.push(PathSeq {
                seed: params.seed(),
                first: u64::from(at) + 1,
                temperature: params.temperature(),
                top_k: params.top_k(),
                top_p: params.top_p(),
                min_p: params.min_p(),
            });
            p.picks.extend((1..=width).map(|i| lane * BLOCK_ROWS + i));
            for i in 0..r.drafts {
                p.from.push(lane * width + i);
                p.onto.push(row + 1 + i);
            }
            row += n;
        }
        Some(p)
    }

    /// Blocks a row of a draft block's table names: a sequence's, and those past its end.
    fn draft_table(&self) -> u32 {
        self.spec.max_blocks_per_seq() + own_blocks(self.cfg.block_size)
    }

    /// The blocks, and their drafts into the read-back and the target's token rows.
    pub(super) fn draft(&self, l: &Layout, at: &DraftAt) -> Result<()> {
        let (d, w, own) = self.drafter()?;
        let (s, hidden) = (&self.scratch, self.dims.hidden);
        let rows = at.lanes * BLOCK_ROWS;
        let embed = EmbedParams {
            tokens: self.tw(at.tokens),
            table: self.weights.embed,
            out: s.h,
            status: s.readback,
            rows,
            width: hidden,
            vocab: self.weights.embed_rows(),
            out_stride: hidden,
        };
        // SAFETY: a token a row of the blocks; the scratch's rows.
        unsafe { self.dev.embed(&embed)? };
        let mut add = 0;
        for (layer, w) in (0..).zip(&w.layers) {
            self.norm(rows, s.h, add, w.input_norm, d.eps, s.a)?;
            self.around(rows, &w.attention_conv, || {
                self.block_attention(at, w, layer)
            })?;
            self.norm(rows, s.h, s.b, w.post_attention_norm, d.eps, s.a)?;
            self.around(rows, &w.mlp_conv, || self.block_mlp(rows, w))?;
            add = s.b;
        }
        self.norm(rows, s.h, add, w.norm, d.eps, s.a)?;

        let drafts = at.lanes * at.width;
        let picks = (
            at.picks,
            Arr {
                len: at.picks.len,
                ..l.iota
            },
        );
        let from = (s.a, s.caps.rows);
        self.copy(l, picks, hidden / 2, from, (s.head_in, s.caps.head_rows()))?;
        for first in (0..drafts).step_by(HEAD_ROWS as usize) {
            let n = (drafts - first).min(HEAD_ROWS);
            let x = s.head_in + u64::from(first) * u64::from(hidden) * 2;
            self.bf16(n, x, &self.weights.head, s.logits)?;
            let p = TopParams {
                logits: s.logits,
                ids: own.ids + u64::from(first * TOP) * 4,
                values: own.values + u64::from(first * TOP) * 4,
                rows: n,
                n: self.spec.sampleable_vocab_size,
                stride: self.dims.vocab,
                reserved: 0,
            };
            // SAFETY: a head launch's logits; a row of candidates a draft.
            unsafe { self.dev.own(&Launch::Top(&p))? };
        }
        self.bf16(drafts, s.head_in, &w.selector, own.z)?;
        let scores = ScoresParams {
            ids: own.ids,
            values: own.values,
            anchors: self.tw(at.anchors),
            z: own.z,
            predecessor: w.predecessor,
            successor: w.successor,
            scores: own.scores,
            rows: drafts,
            block: at.width,
            rank: d.rank,
            reserved: 0,
        };
        let out = self.drafts_out(l);
        let path = PathParams {
            ids: own.ids,
            scores: own.scores,
            seqs: self.tw(at.paths),
            drafts: out,
            sequences: at.lanes,
            block: at.width,
        };
        // SAFETY: the drafts' rows, an anchor and a path a lane, and the candidates' ids
        // are below the vocabulary both embeddings have.
        unsafe {
            self.dev.own(&Launch::Scores(&scores))?;
            self.dev.own(&Launch::Path(&path))?;
        }
        let tokens = (self.tw(l.tokens), l.tokens.len);
        self.copy(l, (at.from, at.onto), 1, (out, drafts as usize), tokens)
    }

    /// Where the read-back holds the drafts: after its status and a token a head row.
    fn drafts_out(&self, l: &Layout) -> u64 {
        self.scratch.readback + 4 * (1 + u64::from(l.heads))
    }

    /// `f` from `b` into `a`, between the two sides of a convolution of the rows in `a`,
    /// whose result is left in `b`.
    fn around(&self, rows: u32, w: &ConvW, f: impl FnOnce() -> Result<()>) -> Result<()> {
        let (d, _, own) = self.drafter()?;
        let s = &self.scratch;
        self.bf16(rows, s.a, &w.projection, own.coefficients)?;
        let side = |side: u32| {
            let p = ConvParams {
                x: s.a,
                coefficients: own.coefficients,
                base: w.base,
                out: s.b,
                rows,
                width: self.dims.hidden,
                taps: d.taps,
                groups: d.groups,
                side,
                block: BLOCK_ROWS,
            };
            // SAFETY: whole blocks of the scratch's rows, and a coefficient row each.
            unsafe { self.dev.own(&Launch::Conv(&p)) }
        };
        side(0)?;
        f()?;
        side(1)
    }

    fn block_attention(&self, at: &DraftAt, w: &DraftLayerW, layer: u32) -> Result<()> {
        let (d, all, _) = self.drafter()?;
        let (s, rows) = (&self.scratch, at.lanes * BLOCK_ROWS);
        let (qw, kw, stride) = (d.q_heads * HEAD_DIM, d.kv_heads * HEAD_DIM, w.qkv.n);
        let x = |cols: u32| (s.qkvg + u64::from(cols) * 2, stride);
        self.bf16(rows, s.b, &w.qkv, s.qkvg)?;
        let of = |weight| HeadsOf {
            positions: at.positions,
            weight,
            eps: d.eps,
            scale: 0.0,
            rope: Some(all.rope),
        };
        self.heads(rows, x(0), (s.q, d.q_heads), &of(w.q_norm))?;
        self.heads(rows, x(qw), (s.k, d.kv_heads), &of(w.k_norm))?;
        let kv = (DRAFTER, layer);
        self.kv_write(rows, at.rows.targets, kv, x(qw + kw))?;
        let of = AttendOf {
            q_heads: d.q_heads,
            scale: d.scale,
            last: at.last,
            block: true,
        };
        self.attend(rows, &of, &at.rows, kv)?;
        self.bf16(rows, s.y, &w.o, s.a)
    }

    fn block_mlp(&self, rows: u32, w: &DraftLayerW) -> Result<()> {
        let (d, _, own) = self.drafter()?;
        let s = &self.scratch;
        self.bf16(rows, s.b, &w.gate_up, s.gate_up)?;
        let gate = GateParams {
            a: s.gate_up + u64::from(d.inner) * 2,
            g: s.gate_up,
            out: own.mlp,
            rows,
            width: d.inner,
            a_stride: 2 * d.inner,
            g_stride: 2 * d.inner,
            out_stride: d.inner,
            silu: 1,
        };
        // SAFETY: the stacked gate and up rows, and as many of the MLP's.
        unsafe { self.dev.own(&Launch::Gate(&gate))? };
        self.bf16(rows, own.mlp, &w.down, s.a)
    }

    /// Keeps the rows' streams in `h` after `layer`, if the context is made from them.
    pub(super) fn keep_stream(&self, l: &Layout, layer: usize) -> Result<()> {
        if l.context.len == 0 {
            return Ok(());
        }
        let (d, _, own) = self.drafter()?;
        let (s, hidden) = (&self.scratch, self.dims.hidden);
        let rows = s.caps.rows;
        for (i, _) in (d.layers.iter().enumerate()).filter(|(_, l)| **l == layer) {
            let to = own.streams + i as u64 * u64::from(hidden) * 2;
            let to = (to, rows * d.layers.len() - i);
            let at = (
                Arr {
                    len: l.spread.len,
                    ..l.iota
                },
                l.spread,
            );
            self.copy(l, at, hidden / 2, (s.h, rows), to)?;
        }
        Ok(())
    }

    /// The rows' context at every drafter layer.
    pub(super) fn context(&self, l: &Layout) -> Result<()> {
        let (d, w, own) = self.drafter()?;
        let s = &self.scratch;
        self.bf16(l.rows, own.streams, &w.fc, s.a)?;
        self.norm(l.rows, s.a, 0, w.hidden_norm, d.eps, s.b)?;
        let (qw, kw) = (d.q_heads * HEAD_DIM, d.kv_heads * HEAD_DIM);
        for (layer, w_) in (0..).zip(&w.layers) {
            // The key and value rows of the stacked projections.
            let kv = Bf16W {
                addr: w_.qkv.addr + u64::from(qw) * u64::from(w_.qkv.k) * 2,
                n: 2 * kw,
                ..w_.qkv
            };
            self.bf16(l.rows, s.b, &kv, s.qkvg)?;
            let of = HeadsOf {
                positions: l.positions,
                weight: w_.k_norm,
                eps: d.eps,
                scale: 0.0,
                rope: Some(w.rope),
            };
            self.heads(l.rows, (s.qkvg, kv.n), (s.k, d.kv_heads), &of)?;
            let v = (s.qkvg + u64::from(kw) * 2, kv.n);
            self.kv_write(l.rows, l.context, (DRAFTER, layer), v)?;
        }
        Ok(())
    }
}
