//! The host's half of a step: each pass's rows laid out as the program reads them (the
//! token ids and n-gram contexts, the DeltaNet sequences, the row copies that stage and
//! keep the recurrences' inputs, the attention's positions and page tables), packed into
//! one table per pass ([`program::Words`]), and the launches that take such a table.
//!
//! A pass's page and KV tables are one a sequence: a sequence's rows share its tables,
//! each row naming its sequence's ([`AttnAt::row_table`]), so a pass's tables grow with
//! its sequences and their context, not with its rows.

use super::super::list::{list_len, partials_per_query};
use super::program::{
    Arr, AttnAt, DrafterAt, Fa2ListAt, Item, ItemsAt, ListAt, SampleAt, TargetAt, Words, buf, ident,
};
use super::*;
use crate::deltanet::{DnSeq, SEQ_WRITES};
use crate::fa2_d256::{Fa2Geometry, LIST_SPLIT_KEYS, fa2_plan_split, own_passes};
use crate::mimo::attention::{AttnRequest, PassCaps};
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
    /// Store the state after the tokens but the drafts into the slot's live image.
    pub live_store: bool,
    /// The last of `host` are this many drafts: their KV is written, the state past the
    /// host tokens is not kept.
    pub drafts: u32,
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
    /// The position after the host tokens.
    fn host_end(&self) -> u32 {
        self.end() - self.drafts
    }
}

/// What a decode rung reserves for one pass's lists: the page words, and in the fast
/// profile the FA2 pass's reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ListCaps {
    /// Groups the rows' page tables cover ([`RungCaps::with_width`]).
    pub width: u32,
    /// The pass's sequences, a page table (and a KV table) each.
    pub seqs: usize,
    pub fa2: Option<PassCaps>,
}

/// What a decode rung reserves for a target pass's lists that vary with its rows'
/// positions and sources: staged positions, and the copies staging and keeping them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TargetCaps {
    pub staged: usize,
    pub stage_conv: usize,
    pub stage_ab: usize,
    pub post_conv: usize,
    pub post_ab: usize,
    pub ng_stage: usize,
    pub ng_post: usize,
    pub list: ListCaps,
}

/// What a decode rung reserves for a drafter pass's lists: the closing groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DrafterCaps {
    pub close: usize,
    pub list: ListCaps,
}

/// What a decode rung reserves for each pass: the target over the host tokens and drafts
/// (`a`), the drafter over the host positions (`lead`, before the target when drafting,
/// after it when not) and at each depth (`chain`), and the kept streams' copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RungCaps {
    pub a: TargetCaps,
    pub lead: DrafterCaps,
    pub chain: DrafterCaps,
    pub keep: usize,
}

impl RungCaps {
    /// `self` with every pass's tables `width` groups wide.
    pub(super) fn with_width(mut self, width: u32) -> RungCaps {
        for l in [&mut self.a.list, &mut self.lead.list, &mut self.chain.list] {
            l.width = width;
        }
        self
    }

    /// Inert copies the largest padded list may hold, at `group` positions a group.
    pub(super) fn pad(&self, group: usize) -> usize {
        let t = |c: &TargetCaps| {
            [
                c.stage_conv,
                c.stage_ab,
                c.post_conv,
                c.post_ab,
                c.ng_stage,
                c.ng_post,
            ]
            .into_iter()
            .max()
            .unwrap_or(0)
        };
        [
            t(&self.a),
            self.keep,
            self.lead.close * group,
            self.chain.close * group,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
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
            pad: 0,
        }
    }

    /// `slot`'s drafter tables over its first `width` groups, `width + 1` words: its page
    /// table (logical page `j` to its page id), and from its second word its scores'
    /// table, entry group `j` (entries `j · group ..`, positions one later) to the page
    /// its compressed key is kept in, the page of position `(j + 1) · group`; −1 where no
    /// block is mapped, and past the whole context.
    fn drafter_tables(&self, slot: Slot, width: u32) -> Vec<i32> {
        let mut t = self.page_table(slot, DRAFTER, (width + 1).min(self.dims.table_width()));
        t.resize(width as usize + 1, -1);
        t
    }

    fn page_of(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        let g = self.dims.group;
        let bs = self.cfg.block_size;
        self.block_of(slot, group, pos) * (bs / g) + (pos % bs) / g
    }

    /// A target pass over `runs`, its token rows consecutive from 0.
    pub(super) fn target_at(
        &self,
        runs: &[Run],
        caps: Option<&TargetCaps>,
    ) -> Result<(TargetAt, Words)> {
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
        let (mut seq_slots, mut row_table, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        let (mut t, mut st, mut cv, mut nv) = (0u32, 0u32, 0u32, 0u32);
        let last = runs
            .iter()
            .filter(|r| r.n() > 0)
            .map(|r| r.start + r.n() - 1)
            .max();
        (a.width, a.kv_width) = self.pass_widths(last, caps.map(|c| c.list.width));
        a.table_stride = a.width;
        for r in runs {
            let (f, n) = (r.fold(), r.n());
            let table = n32(seq_slots.len());
            if n > 0 {
                tx.extend(self.page_table(r.slot, TARGET, a.width));
                seq_slots.push(r.slot);
            }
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
                live_after: if r.live_store {
                    f + n - r.drafts
                } else {
                    f + n + 1
                },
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
                        hist(r.host_end()) + j,
                        buf::C_LIVE,
                        r.slot * rpi + j,
                    ));
                }
                for j in 0..hn {
                    ng_post.push(Item::new(
                        buf::N_CONV,
                        nhist(r.host_end()) + j,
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
                row_table.push(table);
                entries.push(pos);
            }
            tokens.extend_from_slice(&r.host);
            contexts.extend_from_slice(&r.contexts);
            t += n;
            st += f + n;
            cv += 3 + f + n;
            nv += hn + f + n;
        }
        // The DeltaNet's step reads the staging lists as tables by staged row: item `i`
        // stages row `i`; and an output row's position is its item's source row.
        let dense =
            |v: &[Item], to: u32| v.iter().enumerate().all(|(i, it)| it.dst == (to, n32(i)));
        debug_assert!(dense(&stage_conv, buf::C_CONV) && dense(&stage_ab, buf::A_STAGED));
        debug_assert!(o_rows.iter().all(|it| it.src.0 == buf::O_STAGED));
        let rows = t as usize;
        a.rope = w.pod(&rope);
        a.targets = w.pod(&targets);
        a.xpos = a.rope;
        a.epos = a.rope;
        let tables = caps.map(|c| c.list.seqs * a.width as usize);
        a.tx = w.pod_to(&tx, tables, "page tables")?;
        a.ts = a.tx;
        a.row_table = w.pod(&row_table);
        self.list_at(
            &mut w,
            &mut a,
            (&seq_slots, &entries),
            TARGET,
            caps.map(|c| &c.list),
        )?;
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
            window: w.pod_to(&window, caps.map(|c| c.staged), "staged positions")?,
            staged: caps.map_or(st as usize, |c| c.staged),
            stage_conv: w.items_to(&stage_conv, caps.map(|c| c.stage_conv), "conv staging")?,
            stage_ab: w.items_to(&stage_ab, caps.map(|c| c.stage_ab), "gate staging")?,
            post_conv: w.items_to(&post_conv, caps.map(|c| c.post_conv), "conv keeping")?,
            post_ab: w.items_to(&post_ab, caps.map(|c| c.post_ab), "gate keeping")?,
            o_rows: w.items(&o_rows),
            ng_window: w.pod(&ng_window),
            ng_stage: w.items_to(&ng_stage, caps.map(|c| c.ng_stage), "n-gram staging")?,
            ng_post: w.items_to(&ng_post, caps.map(|c| c.ng_post), "n-gram keeping")?,
            ident: w.pod(&ident(rows * self.dims.top_k as usize)),
            attn: a,
        };
        at.words = w.w.len();
        Ok((at, w))
    }

    /// The rows' lists as pages ([`super::super::list`]) and their sequences' KV tables
    /// (one a slot of `seq_slots`) into `w`: each row's page count and last page from its
    /// list's length, its pages left for each layer to write. The target's pages are its groups; the drafter's keys sit one
    /// past its groups, a page a position. In the fast profile, the FA2 pass over them,
    /// one request a row, planned from the lengths alone.
    /// With `caps`, every array at the rung's reservation.
    fn list_at(
        &self,
        w: &mut Words,
        a: &mut AttnAt,
        (seq_slots, entries): (&[Slot], &[u32]),
        group: usize,
        caps: Option<&ListCaps>,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let d = &self.dims;
        let g = d.group;
        let page_size = if a.key_off.is_multiple_of(g) { g } else { 1 };
        let lens: Vec<u32> = entries.iter().map(|&e| list_len(e, g, d.budget)).collect();
        let kv: Vec<i32> = seq_slots
            .iter()
            .flat_map(|&s| self.kv_table(s, group, a.kv_width))
            .collect();
        let tables = caps.map(|c| c.seqs * a.kv_width as usize);
        a.kv = w.pod_to(&kv, tables, "KV tables")?;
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
            partial_rows: n32(entries.len()) * partials_per_query(d.list_cap()),
        };
        let plan = fa2_plan_split(&requests, &geo, LIST_SPLIT_KEYS)?;
        let [pass] = own_passes(&plan)?[..] else {
            return Err(CudaError::new("a fast attention of more than one pass"));
        };
        let pass_caps = match caps.and_then(|c| c.fa2) {
            Some(c) => c,
            None if caps.is_some() => {
                return Err(CudaError::new("a fast rung without its FA2 caps"));
            }
            None => pass.caps,
        };
        let p = plan.padded_pass(0, &pass_caps)?;
        // On a rung, the arrays a pass's work varies in at their reservations.
        let work = caps.map(|_| pass_caps.work_items as usize);
        a.list = Some(ListAt {
            page_size,
            indptr: w.pod(&p.indptr),
            last_page_len: w.pod(&p.last_page_len),
            fa2: Some(Fa2ListAt {
                caps: pass_caps,
                out_row: pass.out_row,
                q_indptr: w.pod(&p.q_indptr),
                request_indices: w.pod_to(&p.request_indices, work, "work items")?,
                qo_tile_indices: w.pod_to(&p.qo_tile_indices, work, "work items")?,
                kv_tile_indices: w.pod_to(&p.kv_tile_indices, work, "work items")?,
                o_indptr: w.pod(&p.o_indptr),
                merge_indptr: w.pod_to(
                    &p.merge_indptr,
                    caps.map(|_| pass_caps.merge_words()),
                    "merge rows",
                )?,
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
        caps: Option<&DrafterCaps>,
    ) -> Result<(DrafterAt, Words)> {
        let bs = self.cfg.block_size;
        let g = self.dims.group;
        let unit = |page: u32, slot: u32| page * (g + 1) + slot;
        let mut w = Words::default();
        let mut a = AttnAt {
            key_off: 1,
            ..AttnAt::default()
        };
        let last = rows.iter().map(|r| r.s).max();
        (a.width, a.kv_width) = self.pass_widths(last, caps.map(|c| c.list.width));
        let tw = a.width as usize;
        // A sequence's page table holds one entry past the pass's groups: its score table
        // is the same words from the second ([`Self::drafter_tables`]).
        let stride = tw + 1;
        a.table_stride = n32(stride);
        let (mut rope, mut targets, mut xpos, mut tx) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut seq_slots, mut row_table, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        let (mut stage_in, mut stage_out, mut cpos) = (Vec::new(), Vec::new(), Vec::new());
        // Each close's entry group, the one its table maps to its staging page.
        let mut close_group = Vec::new();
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
            if seq_slots.last() != Some(&r.slot) {
                tx.extend(self.drafter_tables(r.slot, a.width));
                seq_slots.push(r.slot);
            }
            row_table.push(n32(seq_slots.len() - 1));
            entries.push(s - 1);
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
                close_group.push((s - 1) / g);
                cpos.push(s - 1);
            }
        }
        if let Some(c) = caps {
            // Inert closes: each compresses a staging page of its own into its own slot,
            // its keys copied nowhere.
            if cpos.len() > c.close {
                return Err(super::program::past_cap("closes", cpos.len(), c.close));
            }
            for c in cpos.len()..c.close {
                stage_in.extend((0..g as usize).map(|i| Item::pad(c * g as usize + i)));
                stage_out.push(Item::pad(c));
                close_group.push(0);
                cpos.push(g - 1);
            }
        }
        // The closes' tables, overlapping at a stride of one word: after the most groups
        // `j` any close's entry lies at, word `j + c` holds close `c`'s staging page, and
        // close `c`'s table starts its entry group before it.
        let first = close_group.iter().copied().max().unwrap_or(0);
        let mut ctab = vec![-1i32; first as usize];
        ctab.extend((0..close_group.len()).map(|c| i32::try_from(c).expect("a staging page")));
        let close_table: Vec<u32> = close_group
            .iter()
            .enumerate()
            .map(|(c, &j)| first + n32(c) - j)
            .collect();
        a.rope = w.pod(&rope);
        a.targets = w.pod(&targets);
        a.xpos = w.pod(&xpos);
        a.epos = a.rope;
        a.tx = w.pod_to(&tx, caps.map(|c| c.list.seqs * stride), "page tables")?;
        a.ts = Arr {
            at: a.tx.at + 1,
            len: a.tx.len.saturating_sub(1),
        };
        a.row_table = w.pod(&row_table);
        a.close = cpos.len();
        a.stage_in = w.items(&stage_in);
        a.stage_out = w.items(&stage_out);
        a.ctab = w.pod_to(&ctab, caps.map(|c| tw + c.close), "close tables")?;
        a.close_table = w.pod(&close_table);
        a.cpos = w.pod(&cpos);
        self.list_at(
            &mut w,
            &mut a,
            (&seq_slots, &entries),
            DRAFTER,
            caps.map(|c| &c.list),
        )?;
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
        let (at, words) = self.drafter_at(rows, kv_only, None)?;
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
    pub(super) fn hidden_words(
        &self,
        items: &[(u32, u32, u32, u32)],
        cap: Option<usize>,
    ) -> Result<(ItemsAt, Words)> {
        let items: Vec<Item> = items
            .iter()
            .map(|&(sb, sr, db, dr)| Item::new(sb, sr, db, dr))
            .collect();
        let mut w = Words::default();
        Ok((w.items_to(&items, cap, "kept streams")?, w))
    }

    /// [`Self::hidden_words`]'s copies, uploaded and run at once (after a step's
    /// read-back).
    pub(super) fn copy_hidden(&mut self, items: &[(u32, u32, u32, u32)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let (it, w) = self.hidden_words(items, None)?;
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

    /// Runs `prog`'s operations from its table, uploaded once into the table ring.
    pub(super) fn run_program(
        &mut self,
        prog: &Program,
        chain_logits: &mut [Vec<Vec<f32>>],
    ) -> Result<()> {
        let base = self.upload_words(&prog.words)?;
        self.run_ops(&prog.ops, base, chain_logits)
    }

    /// `ops` in order over their tables in the program's table at `base`: the launches of
    /// their passes and nothing else, but for the drafter's logits a recording executor
    /// reads back.
    pub(super) fn run_ops(
        &self,
        ops: &[(Op, usize)],
        base: u64,
        chain_logits: &mut [Vec<Vec<f32>>],
    ) -> Result<()> {
        for (op, at) in ops {
            if let Op::Record(rows) = op {
                for &(d, row) in rows {
                    chain_logits[d].push(self.drafter_logits(row)?);
                }
            } else {
                self.launch_op(op, base + 4 * *at as u64)?;
            }
        }
        Ok(())
    }

    /// A pass's launches over its table at `tb`.
    pub(super) fn launch_op(&self, op: &Op, tb: u64) -> Result<()> {
        match op {
            Op::Target(t) => self.target_forward(t, tb),
            Op::Head(it, row0) => self.target_head(it, tb, *row0),
            Op::Drafter(d) => self.drafter_forward(d, tb),
            Op::Draw(rows, depth, drafting) => self.draw_depth(*rows, *drafting, *depth, tb),
            Op::Hidden(it) => {
                let bufs = self.hid_bufs();
                self.copy_groups(tb, &[(it, self.dims.sw() as usize / 2, &bufs)])
            }
            Op::Sample(s, drafting) => self.sample_step(s, tb, *drafting),
            Op::Record(_) => Err(CudaError::new("a read-back is no launch")),
        }
    }
}

/// One operation of a step's program: a pass over its table, or (recording only) a
/// read of the drafter's logits rows `(drafting row, logits row)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    Target(Box<TargetAt>),
    Head(ItemsAt, u32),
    Drafter(Box<DrafterAt>),
    Draw(Arr, usize, usize),
    Hidden(ItemsAt),
    Sample(SampleAt, usize),
    Record(Vec<(usize, usize)>),
}

/// A step's operations and their tables, laid end to end and uploaded once: a rung's
/// step's (and an eager step's with the overlap off).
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
