//! The host's half of a step: each pass's rows laid out as the program reads them (the
//! token ids and n-gram contexts, the DeltaNet sequences, the row copies that stage and
//! keep the recurrences' inputs, the attention's positions and page tables), packed into
//! one table per pass ([`program::Words`]), and the launches that take such a table.

use super::super::list::{list_len, partials_per_query};
use super::program::{
    Arr, AttnAt, DrafterAt, Fa2ListAt, Item, ItemsAt, ListAt, SampleAt, TargetAt, Words, buf, ident,
};
use super::*;
use crate::deltanet::{DnSeq, SEQ_WRITES};
use crate::fa2_d256::{Fa2Geometry, fa2_plan, own_passes};
use crate::mimo::attention::AttnRequest;
use crate::qwen::abi::NO_TARGET;
use crate::sampler::SampleRow;

/// One run through the target (or, with no tokens, a fold alone).
#[derive(Clone, Debug)]
pub(super) struct Run {
    pub slot: Slot,
    /// The first new position.
    pub start: u32,
    pub host: Vec<u32>,
    /// Per token, its n-gram context (`ngram_size - 1` ids, oldest first).
    pub contexts: Vec<u32>,
    pub src: Src,
    /// The position the source stands at: the kept positions `src_pos .. start` are
    /// folded from the tail first.
    pub src_pos: u32,
    /// State writes `(len, buffer)`, ascending.
    pub writes: Vec<(u32, u32)>,
    /// Store the state after the tokens into the slot's live image.
    pub live_store: bool,
    /// New positions at or past this join the tail.
    pub tail_from: u32,
    /// Write the tokens' KV and indexer keys.
    pub kv: bool,
}

impl Run {
    fn fold(&self) -> u32 {
        self.start - self.src_pos
    }
    fn n(&self) -> u32 {
        n32(self.host.len())
    }
    fn end(&self) -> u32 {
        self.start + self.n()
    }
}

/// A token value naming lane `x - LANE` of the drafts (`[depth][drafting rows]` words
/// of [`B::Lanes`]): its table word is written on the device, after the draw.
pub(super) const LANE: u32 = 1 << 31;

/// `toks` into `w` with each lane-named value zero, and the copies writing those lanes'
/// drafts into it.
fn lane_tokens(w: &mut Words, toks: &[u32]) -> (Arr, Vec<Item>) {
    let arr = w.pod(
        &toks
            .iter()
            .map(|&t| if t >= LANE { 0 } else { t })
            .collect::<Vec<_>>(),
    );
    let items = toks
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t >= LANE)
        .map(|(i, &t)| Item::new(buf::L_LANES, t - LANE, buf::L_TABLE, n32(arr.at + i)))
        .collect();
    (arr, items)
}

/// One drafter row at position `s`: the token there (or its lane, [`LANE`]), the target's streams at `s - 1`
/// (a hidden-width buffer row), and its row of the head's logits, if drawn from.
#[derive(Clone, Copy, Debug)]
pub(super) struct DraftRow {
    pub slot: Slot,
    pub s: u32,
    pub token: u32,
    pub hidden: (u32, u32),
    pub head: Option<u32>,
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    /// Conv rows (of `conv_dim` f32) per image.
    fn conv_rows_per_image(&self) -> u32 {
        n32(self.pools.image_stride / (self.dims.conv_dim() as usize * 4))
    }

    /// N-gram rows (of `streams · hidden` f32) per image.
    fn ng_rows_per_image(&self) -> u32 {
        n32(self.pools.image_stride / (self.dims.sw() as usize * 4))
    }

    /// Row `j` of a source's conv history at any DeltaNet layer.
    fn hist_row(&self, s: Src, j: u32) -> (u32, u32) {
        let rpi = self.conv_rows_per_image();
        match s {
            Src::Zero => (buf::C_ZERO, j),
            Src::Live(slot) => (buf::C_LIVE, slot * rpi + j),
            Src::Buffer(b) => (buf::C_STATES, b * rpi + j),
        }
    }

    /// Row `j` of a source's n-gram history at any injection.
    fn ng_hist_row(&self, s: Src, j: u32) -> (u32, u32) {
        let rpi = self.ng_rows_per_image();
        match s {
            Src::Zero => (buf::N_ZERO, j),
            Src::Live(slot) => (buf::N_LIVE, slot * rpi + j),
            Src::Buffer(b) => (buf::N_STATES, b * rpi + j),
        }
    }

    fn src_addr(&self, s: Src) -> u64 {
        match s {
            Src::Zero => 0,
            Src::Live(slot) => self.live_addr(slot),
            Src::Buffer(b) => self.state_addr(b),
        }
    }

    /// What a step needs of the scratch: its first target pass over `runs`, a second of
    /// `rows_b` rows, drafter passes of up to `drafter` rows, `head` rows of logits.
    pub(super) fn need_of(&self, runs: &[Run], rows_b: usize, drafter: usize, head: usize) -> Need {
        let h = self.dims.ng_hist as usize;
        let rows: usize = runs.iter().map(|r| r.host.len()).sum();
        let staged: usize = runs.iter().map(|r| (r.fold() + r.n()) as usize).sum();
        Need {
            rows: rows.max(rows_b).max(drafter),
            staged,
            conv_rows: staged + 3 * runs.len(),
            ng_rows: staged + h * runs.len(),
            head,
            close: drafter,
            samples: 0,
            drafting: 0,
        }
    }

    /// The page table of `slot`'s drafter group for its scores: entry group `j` (entries
    /// `j · group ..`, positions one later) to the page its compressed key is kept in, the
    /// page of position `(j + 1) · group`; −1 where no block is mapped.
    fn drafter_score_table(&self, slot: Slot) -> Vec<i32> {
        let mut t = self.page_table(slot, DRAFTER);
        t.rotate_left(1);
        let n = t.len();
        t[n - 1] = -1;
        t
    }

    fn page_of(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        let g = self.dims.group;
        let bs = self.cfg.block_size;
        self.block_of(slot, group, pos) * (bs / g) + (pos % bs) / g
    }

    /// A target pass over `runs`, its token rows consecutive from 0.
    pub(super) fn target_at(&self, runs: &[Run]) -> Result<(TargetAt, Words)> {
        let bs = self.cfg.block_size;
        let rpi = self.conv_rows_per_image();
        let nrpi = self.ng_rows_per_image();
        let hn = self.dims.ng_hist;
        let mut w = Words::default();
        let (mut stage_conv, mut stage_ab, mut post_conv, mut post_ab, mut o_rows) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut ng_stage, mut ng_post) = (Vec::new(), Vec::new());
        let (mut seqs, mut window, mut ng_window) = (Vec::new(), Vec::new(), Vec::new());
        let (mut tokens, mut contexts) = (Vec::new(), Vec::new());
        let mut a = AttnAt::default();
        let (mut rope, mut targets, mut tx) = (Vec::new(), Vec::new(), Vec::new());
        let (mut t, mut st, mut cv, mut nv) = (0u32, 0u32, 0u32, 0u32);
        for r in runs {
            let (f, n) = (r.fold(), r.n());
            assert!(
                r.writes.len() <= SEQ_WRITES,
                "more state writes in one row than the kernel takes"
            );
            let mut seq = DnSeq {
                src: self.src_addr(r.src),
                live: if r.live_store {
                    self.live_addr(r.slot)
                } else {
                    0
                },
                first: st,
                count: f + n,
                out_from: f,
                live_after: if r.live_store { f + n } else { f + n + 1 },
                writes: n32(r.writes.len()),
                ..DnSeq::default()
            };
            for (j, &(len, b)) in r.writes.iter().enumerate() {
                seq.write_after[j] = len - r.src_pos;
                seq.write_dst[j] = self.state_addr(b);
            }
            seqs.push(seq);
            window.extend((0..f + n).map(|j| cv + j));
            for j in 0..3 {
                let (b, row) = self.hist_row(r.src, j);
                stage_conv.push(Item::new(b, row, buf::C_CONV, cv + j));
            }
            for j in 0..hn {
                let (b, row) = self.ng_hist_row(r.src, j);
                ng_stage.push(Item::new(b, row, buf::N_CONV, nv + j));
            }
            for j in 0..f {
                let ti = self.tail_index(r.slot, r.src_pos + j);
                stage_conv.push(Item::new(buf::C_TAIL, ti, buf::C_CONV, cv + 3 + j));
                stage_ab.push(Item::new(buf::A_TAIL, ti, buf::A_STAGED, st + j));
                ng_stage.push(Item::new(buf::N_TAIL, ti, buf::N_CONV, nv + hn + j));
            }
            for j in 0..n {
                stage_conv.push(Item::new(buf::C_NEW, t + j, buf::C_CONV, cv + 3 + f + j));
                stage_ab.push(Item::new(buf::A_NEW, t + j, buf::A_STAGED, st + f + j));
                ng_window.push(nv + f + j);
            }
            // The histories after `len`: the conv's positions `len - 3 .. len`, the
            // injection's `len - hist .. len`.
            let hist = |len: u32| cv + (len - r.src_pos);
            let nhist = |len: u32| nv + (len - r.src_pos);
            for &(len, b) in &r.writes {
                for j in 0..3 {
                    post_conv.push(Item::new(
                        buf::C_CONV,
                        hist(len) + j,
                        buf::C_STATES,
                        b * rpi + j,
                    ));
                }
                for j in 0..hn {
                    ng_post.push(Item::new(
                        buf::N_CONV,
                        nhist(len) + j,
                        buf::N_STATES,
                        b * nrpi + j,
                    ));
                }
            }
            if r.live_store {
                for j in 0..3 {
                    post_conv.push(Item::new(
                        buf::C_CONV,
                        hist(r.end()) + j,
                        buf::C_LIVE,
                        r.slot * rpi + j,
                    ));
                }
                for j in 0..hn {
                    ng_post.push(Item::new(
                        buf::N_CONV,
                        nhist(r.end()) + j,
                        buf::N_LIVE,
                        r.slot * nrpi + j,
                    ));
                }
            }
            for j in 0..n {
                let pos = r.start + j;
                if pos >= r.tail_from {
                    let ti = self.tail_index(r.slot, pos);
                    post_conv.push(Item::new(buf::C_CONV, cv + 3 + f + j, buf::C_TAIL, ti));
                    post_ab.push(Item::new(buf::A_STAGED, st + f + j, buf::A_TAIL, ti));
                    ng_post.push(Item::new(buf::N_CONV, nv + hn + f + j, buf::N_TAIL, ti));
                }
                o_rows.push(Item::new(buf::O_STAGED, st + f + j, buf::O_ROWS, t + j));
                rope.push(pos);
                targets.push(if r.kv {
                    self.writable_block(r.slot, TARGET, pos) * bs + pos % bs
                } else {
                    NO_TARGET
                });
                tx.extend(self.page_table(r.slot, TARGET));
                a.slots.push(r.slot);
                a.entries.push(pos);
            }
            tokens.extend_from_slice(&r.host);
            contexts.extend_from_slice(&r.contexts);
            t += n;
            st += f + n;
            cv += 3 + f + n;
            nv += hn + f + n;
        }
        let rows = t as usize;
        a.rope = w.pod(&rope);
        a.targets = w.pod(&targets);
        a.xpos = a.rope;
        a.epos = a.rope;
        a.tx = w.pod(&tx);
        a.ts = a.tx;
        self.list_at(&mut w, &mut a, TARGET)?;
        let (tokens, mut lanes) = lane_tokens(&mut w, &tokens);
        let (contexts, more) = lane_tokens(&mut w, &contexts);
        lanes.extend(more);
        let lanes = w.items(&lanes);
        let mut at = TargetAt {
            rows,
            tokens,
            contexts,
            lanes,
            words: 0,
            runs: seqs.len(),
            seqs: w.pod(&seqs),
            window: w.pod(&window),
            staged: st as usize,
            stage_conv: w.items(&stage_conv),
            stage_ab: w.items(&stage_ab),
            post_conv: w.items(&post_conv),
            post_ab: w.items(&post_ab),
            o_rows: w.items(&o_rows),
            ng_window: w.pod(&ng_window),
            ng_stage: w.items(&ng_stage),
            ng_post: w.items(&ng_post),
            ident: w.pod(&ident(rows * self.dims.top_k as usize)),
            attn: a,
        };
        at.words = w.w.len();
        Ok((at, w))
    }

    /// The rows' lists as pages ([`super::super::list`]) and their KV tables into `w`:
    /// each row's page count and last page from its list's length, its pages left for
    /// each layer to write. The target's pages are its groups; the drafter's keys sit one
    /// past its groups, a page a position. In the fast profile, the FA2 pass over them,
    /// one request a row, planned from the lengths alone.
    fn list_at(&self, w: &mut Words, a: &mut AttnAt, group: usize) -> Result<()> {
        if a.entries.is_empty() {
            return Ok(());
        }
        let d = &self.dims;
        let g = d.group;
        let page_size = if a.key_off.is_multiple_of(g) { g } else { 1 };
        let lens: Vec<u32> = a
            .entries
            .iter()
            .map(|&e| list_len(e, g, d.budget))
            .collect();
        let kv: Vec<i32> = a
            .slots
            .iter()
            .flat_map(|&s| self.kv_table(s, group))
            .collect();
        a.kv = w.pod(&kv);
        if !self.fast {
            let mut indptr = vec![0u32];
            for &n in &lens {
                indptr.push(indptr.last().copied().unwrap_or(0) + n.div_ceil(page_size));
            }
            let last: Vec<u32> = lens
                .iter()
                .map(|&n| n - (n - 1) / page_size * page_size)
                .collect();
            a.list = Some(ListAt {
                page_size,
                indices: w.pod(&vec![0u32; *indptr.last().unwrap_or(&0) as usize]),
                indptr: w.pod(&indptr),
                last_page_len: w.pod(&last),
                fa2: None,
            });
            return Ok(());
        }
        let requests: Vec<AttnRequest> = lens
            .iter()
            .enumerate()
            .map(|(r, &n)| AttnRequest {
                q_start: n32(r),
                qo_len: 1,
                pages: vec![0; n.div_ceil(page_size) as usize],
                kv_start: 0,
                kv_len: n,
            })
            .collect();
        let geo = Fa2Geometry {
            group_size: d.q_heads / d.kv_heads,
            page_size,
            partial_rows: n32(a.entries.len()) * partials_per_query(d.list_cap()),
        };
        let plan = fa2_plan(&requests, &geo)?;
        let [pass] = own_passes(&plan)?[..] else {
            return Err(CudaError::new("a fast attention of more than one pass"));
        };
        let p = plan.padded_pass(0, &pass.caps)?;
        a.list = Some(ListAt {
            page_size,
            indptr: w.pod(&p.indptr),
            indices: w.pod(&p.indices),
            last_page_len: w.pod(&p.last_page_len),
            fa2: Some(Fa2ListAt {
                caps: pass.caps,
                out_row: pass.out_row,
                q_indptr: w.pod(&p.q_indptr),
                request_indices: w.pod(&p.request_indices),
                qo_tile_indices: w.pod(&p.qo_tile_indices),
                kv_tile_indices: w.pod(&p.kv_tile_indices),
                o_indptr: w.pod(&p.o_indptr),
                merge_indptr: w.pod(&p.merge_indptr),
                counts: w.pod(&[p.work_items, plan.split_keys()]),
            }),
        });
        Ok(())
    }

    /// A drafter pass over `rows`, consecutive from 0.
    pub(super) fn drafter_at(
        &self,
        rows: &[DraftRow],
        kv_only: bool,
    ) -> Result<(DrafterAt, Words)> {
        let bs = self.cfg.block_size;
        let g = self.dims.group;
        let tw = self.dims.table_width() as usize;
        let unit = |page: u32, slot: u32| page * (g + 1) + slot;
        let mut w = Words::default();
        let mut a = AttnAt {
            key_off: 1,
            ..AttnAt::default()
        };
        let (mut rope, mut targets, mut xpos, mut tx, mut ts) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut stage_in, mut stage_out, mut ctab, mut cpos) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut hidden, mut head, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
        for (m, r) in rows.iter().enumerate() {
            let s = r.s;
            assert!(s >= 1, "no drafter row at position 0");
            let m = n32(m);
            tokens.push(r.token);
            hidden.push(Item::new(r.hidden.0, r.hidden.1, buf::H_DST, m));
            if let Some(h) = r.head {
                head.push(Item::new(buf::X_DRAFT, m, buf::X_HEAD, h));
            }
            rope.push(s - 1);
            targets.push(self.writable_block(r.slot, DRAFTER, s) * bs + s % bs);
            xpos.push(s);
            tx.extend(self.page_table(r.slot, DRAFTER));
            ts.extend(self.drafter_score_table(r.slot));
            a.slots.push(r.slot);
            a.entries.push(s - 1);
            if s.is_multiple_of(g) {
                // The entry group closing at `s - 1`: positions `s - g + 1 ..= s`.
                let c = n32(cpos.len());
                for i in 0..g {
                    let q = s - g + 1 + i;
                    let src = unit(self.page_of(r.slot, DRAFTER, q), q % g);
                    stage_in.push(Item::new(buf::X_POOL, src, buf::X_STAGE, unit(c, i)));
                }
                let dst = unit(self.page_of(r.slot, DRAFTER, s), g);
                stage_out.push(Item::new(buf::X_STAGE, unit(c, g), buf::X_POOL, dst));
                let mut row = vec![-1i32; tw];
                row[((s - 1) / g) as usize] = i32::try_from(c).expect("a staging page");
                ctab.extend(row);
                cpos.push(s - 1);
            }
        }
        a.rope = w.pod(&rope);
        a.targets = w.pod(&targets);
        a.xpos = w.pod(&xpos);
        a.epos = a.rope;
        a.tx = w.pod(&tx);
        a.ts = w.pod(&ts);
        a.close = cpos.len();
        a.stage_in = w.items(&stage_in);
        a.stage_out = w.items(&stage_out);
        a.ctab = w.pod(&ctab);
        a.cpos = w.pod(&cpos);
        self.list_at(&mut w, &mut a, DRAFTER)?;
        let (tokens, lanes) = lane_tokens(&mut w, &tokens);
        let lanes = w.items(&lanes);
        let mut at = DrafterAt {
            rows: rows.len(),
            tokens,
            lanes,
            words: 0,
            hidden: w.items(&hidden),
            ident: w.pod(&ident(rows.len() * self.dims.top_k as usize)),
            attn: a,
            kv_only,
            head: w.items(&head),
        };
        at.words = w.w.len();
        Ok((at, w))
    }

    /// The drafter over `rows`; unless `kv_only`, its logits at the rows' head rows.
    pub(super) fn drafter_rows(&mut self, rows: &[DraftRow], kv_only: bool) -> Result<()> {
        let (at, words) = self.drafter_at(rows, kv_only)?;
        let tb = self.upload_table(&words)?;
        self.drafter_forward(&at, tb)
    }

    /// The head's table: the target's final-mixer rows `rows` into logit rows.
    pub(super) fn head_words(&self, rows: &[u32]) -> (ItemsAt, Words) {
        let items: Vec<Item> = rows
            .iter()
            .enumerate()
            .map(|(i, &r)| Item::new(buf::X_TARGET, r, buf::X_HEAD, n32(i)))
            .collect();
        let mut w = Words::default();
        (w.items(&items), w)
    }

    /// Row copies between the streams-wide buffers: `(src buffer, row, dst buffer, row)`.
    pub(super) fn hidden_words(&self, items: &[(u32, u32, u32, u32)]) -> (ItemsAt, Words) {
        let items: Vec<Item> = items
            .iter()
            .map(|&(sb, sr, db, dr)| Item::new(sb, sr, db, dr))
            .collect();
        let mut w = Words::default();
        (w.items(&items), w)
    }

    /// [`Self::hidden_words`]'s copies, uploaded and run at once (after a step's
    /// read-back).
    pub(super) fn copy_hidden(&mut self, items: &[(u32, u32, u32, u32)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let (it, w) = self.hidden_words(items);
        let tb = self.upload_table(&w)?;
        let bufs = self.hid_bufs();
        self.copy_groups(tb, &[(&it, self.dims.sw() as usize / 2, &bufs)])
    }

    /// One depth's draw rows.
    pub(super) fn draw_words(&self, rows: &[SampleRow]) -> (Arr, Words) {
        let mut w = Words::default();
        (w.pod(rows), w)
    }

    /// The plain draws and chain acceptance.
    pub(super) fn sample_words(
        &self,
        plain: &[SampleRow],
        targets: &[SampleRow],
        accept: &[(SampleRow, u32, u32)],
    ) -> (SampleAt, Words) {
        let mut w = Words::default();
        let rows: Vec<SampleRow> = accept.iter().map(|a| a.0).collect();
        let draft: Vec<u32> = (0..accept.len()).map(n32).collect();
        let s = SampleAt {
            plain: w.pod(plain),
            targets: w.pod(targets),
            accept_rows: w.pod(&rows),
            accept_target: w.pod(&accept.iter().map(|a| a.1).collect::<Vec<u32>>()),
            accept_draft: w.pod(&draft),
            accept_drafts: w.pod(&accept.iter().map(|a| a.2).collect::<Vec<u32>>()),
            accepts: accept.len(),
        };
        (s, w)
    }

    /// Runs `prog`'s operations from its table, uploaded once, in order: the launches of
    /// its passes and nothing else, but for the drafter's logits a recording executor
    /// reads back.
    pub(super) fn run_program(
        &mut self,
        prog: &Program,
        chain_logits: &mut [Vec<Vec<f32>>],
    ) -> Result<()> {
        let base = self.upload_words(&prog.words)?;
        for (op, at) in &prog.ops {
            let tb = base + 4 * *at as u64;
            match op {
                Op::Target(t) => self.target_forward(t, tb)?,
                Op::Head(it, row0) => self.target_head(it, tb, *row0)?,
                Op::Drafter(d) => self.drafter_forward(d, tb)?,
                Op::Draw(rows, depth, drafting) => self.draw_depth(*rows, *drafting, *depth, tb)?,
                Op::Hidden(it) => {
                    let bufs = self.hid_bufs();
                    self.copy_groups(tb, &[(it, self.dims.sw() as usize / 2, &bufs)])?;
                }
                Op::Sample(s, drafting) => self.sample_step(s, tb, *drafting)?,
                Op::Record(rows) => {
                    for &(d, row) in rows {
                        chain_logits[d].push(self.drafter_logits(row)?);
                    }
                }
            }
        }
        Ok(())
    }
}

/// One operation of a step's program: a pass over its table, or (recording only) a
/// read of the drafter's logits rows `(drafting row, logits row)`.
pub(super) enum Op {
    Target(Box<TargetAt>),
    Head(ItemsAt, u32),
    Drafter(Box<DrafterAt>),
    Draw(Arr, usize, usize),
    Hidden(ItemsAt),
    Sample(SampleAt, usize),
    Record(Vec<(usize, usize)>),
}

/// A step's operations and their tables, laid end to end: every table is built before
/// any launch, and uploaded once.
#[derive(Default)]
pub(super) struct Program {
    pub ops: Vec<(Op, usize)>,
    pub words: Vec<u32>,
}

/// Tables start at multiples of this many words.
const OP_ALIGN: usize = 64;

impl Program {
    pub(super) fn push(&mut self, op: Op, w: Words) {
        let at = self.words.len().next_multiple_of(OP_ALIGN);
        self.words.resize(at, 0);
        self.words.extend_from_slice(&w.w);
        self.ops.push((op, at));
    }
}
