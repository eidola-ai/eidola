//! [`MuseCpuExecutor`]: the serving core's [`Executor`] over the Muse reference numerics.
//!
//! A drafting row whose last host token is at `p` runs the DFlash-2 drafter first: its
//! block starts at that token (the anchor) and reads the drafter's context KV at the
//! positions before `p`, which earlier steps wrote. The block is always the drafter's
//! whole one, whatever the step asks for, because its rows attend to one another: draft
//! `i` is then the same at every width. The drafts are the path the request's own sampling
//! parameters take through the block's candidates ([`seeded_path`]). Its own keys and values are never stored. One
//! target pass then runs the host tokens and the drafts, and the residual streams it
//! passes through become the drafter's context at every one of those positions. A rejected
//! position's KV, in every group, is rewritten by the next step before anything reads it.

use std::sync::{Arc, Mutex};

use eidola_engine::executor::{Executor, ExecutorError, Slot, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{
    AttentionKind, Bucket, Coverage, DraftSteps, KvGroupSpec, KvRole, ModelSpec,
};
use eidola_engine_model::Matrix;
use eidola_engine_model::muse::weights::AttentionWeights;
use eidola_engine_model::muse::{DraftBlock, LayerKind, MuseDrafter, MuseModel};
use rayon::prelude::*;

use super::selector::seeded_path;
use crate::maintenance::{Group, Log, Maintained, Tiered, memory_inspection};
use crate::page::Tag;
use crate::pool::{GroupLayout, Pool};
use crate::rows::{PositionLogits, output, produce};

/// The global layers' KV group, which holds every position.
const GLOBAL: usize = 0;
/// The sliding layers' KV group.
const SLIDING: usize = 1;
/// The drafter's context KV group, when drafting.
const DRAFTER: usize = 2;

/// Executor configuration: memory geometry. The model fixes the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseCpuExecutorConfig {
    /// Positions per KV block (every group).
    pub block_size: u32,
    /// Physical blocks of the global group, including the null block 0.
    pub num_blocks: u32,
    /// Physical blocks of the sliding group, and of the drafter's when drafting, including
    /// the null block 0. They only ever hold running sequences' live windows and the windows retained at hit points, so
    /// the count is their own: at the released 2,048-position window it is windows, not
    /// sequence lengths, that fill them.
    pub window_blocks: u32,
    /// Host-tier blocks of the global group for demoted idle prefix-cache entries,
    /// including the null block 0; 0 for no host tier. The host pools are locked into
    /// memory, and the executor refuses to start (panics) if that fails.
    pub host_blocks: u32,
    /// Host-tier blocks of the sliding group, and of the drafter's when drafting,
    /// including the null block 0; 0 for no host tier.
    pub window_host_blocks: u32,
    /// Per-sequence state rows.
    pub num_state_slots: u32,
    /// Longest sequence.
    pub max_model_len: u32,
    /// Captured step shapes, ascending.
    pub buckets: Vec<Bucket>,
    /// Drafted tokens per speculative step, fewer than the rows of the drafter's block; 0
    /// disables drafting and the drafter's KV group.
    pub draft_tokens: u32,
    /// The widths drafting steps through with the load, `draft_tokens` the first; none for
    /// that one always.
    pub draft_steps: Option<DraftSteps>,
    /// Token ids the model may emit (the tokenizer's vocabulary); the head's rows past it
    /// take no part in sampling. It comes from the tokenizer, never from the weights.
    pub sampleable_vocab_size: u32,
    /// Testing aid: compute logits at every computed position, keep a [`RowRecord`] of
    /// every row (see [`MuseCpuExecutor::take_records`]), and log every maintenance
    /// operation ([`MuseCpuExecutor::zero_log`] and its siblings). Nothing drains the
    /// logs, so a serving executor leaves this off.
    pub record: bool,
}

/// Everything one row of one step computed, for checking against the dense oracle.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRecord {
    /// The row's state slot.
    pub slot: Slot,
    /// Positions already in KV before the step.
    pub context_len: u32,
    /// Host tokens in the row.
    pub num_tokens: u32,
    /// Tokens at every position so far: the prefix read back through the block tables,
    /// then this step's, its drafts included.
    pub tokens: Vec<u32>,
    /// Logits at every host and drafted position.
    pub target_logits: Vec<(u32, Vec<f32>)>,
    /// The drafter's whole block, if the row drafted. Its own `drafts` are the best-score
    /// path; the row's are in [`RowRecord::drafts`].
    pub block: Option<DraftBlock>,
    /// The drafts the row verified.
    pub drafts: Vec<u32>,
    /// Tokens the row produced.
    pub produced: Vec<u32>,
    /// The row's sampling parameters.
    pub sampling: SamplingParams,
}

/// One position of a step.
#[derive(Clone, Copy, Debug)]
struct Item {
    /// Index of its row in the step.
    row: usize,
    slot: Slot,
    pos: u32,
    token: u32,
}

/// A testing aid: the drafts to verify in place of the drafter's, given the row's tokens
/// at `0..=p` and its own drafts, as many as those.
pub type ReplaceDrafts = Box<dyn Fn(&[u32], &[u32]) -> Vec<u32> + Send + Sync>;

/// The CPU reference executor for Muse Glimmer 1.5. It keeps no per-slot state beside the
/// block tables: a position's row reads nothing of the sequence but its KV.
pub struct MuseCpuExecutor {
    model: Arc<MuseModel>,
    /// When drafting.
    drafter: Option<Arc<MuseDrafter>>,
    replace_drafts: Option<ReplaceDrafts>,
    spec: ModelSpec,
    cfg: MuseCpuExecutorConfig,
    /// [`GLOBAL`], [`SLIDING`] and, when drafting, [`DRAFTER`].
    groups: Vec<Group<Pool>>,
    /// Per layer: its group and its index there.
    layer_kv: Vec<(usize, usize)>,
    records: Mutex<Vec<RowRecord>>,
    log: Log,
    steps: u64,
}

impl std::fmt::Debug for MuseCpuExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MuseCpuExecutor")
            .field("spec", &self.spec)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

impl MuseCpuExecutor {
    /// An executor over `model`, and `drafter` if the configuration drafts. Panics if the
    /// configuration does not fit them, or if the model's layers are not of both kinds (a
    /// truncation may leave one).
    pub fn new(
        model: Arc<MuseModel>,
        drafter: Option<Arc<MuseDrafter>>,
        cfg: MuseCpuExecutorConfig,
    ) -> Self {
        let drafter = drafter.filter(|_| cfg.draft_tokens > 0);
        let widest = (drafter.as_ref()).map_or(0, |d| d.config().block_size as u32 - 1);
        assert!(
            cfg.draft_tokens <= widest,
            "{} drafts a step, and the drafter's block holds {widest}",
            cfg.draft_tokens
        );
        if let Some(d) = &drafter {
            let last = d.config().target_layers.iter().max();
            assert!(
                last.is_none_or(|&l| l < model.config().layers.len()),
                "the drafter reads a layer the model does not run"
            );
            let (d, mc) = (d.config(), model.config());
            assert_eq!(
                (d.vocab_size, d.hidden_size),
                (mc.vocab_size, mc.hidden_size),
                "the drafter's vocabulary and width are not the model's"
            );
            assert!(
                cfg.sampleable_vocab_size as usize >= d.top_k,
                "the drafter keeps {} candidates of {} sampleable ids",
                d.top_k,
                cfg.sampleable_vocab_size
            );
        }
        let mc = model.config();
        assert!(
            cfg.max_model_len as usize <= mc.max_position_embeddings,
            "{} positions, and the model has {}",
            cfg.max_model_len,
            mc.max_position_embeddings
        );
        let a = &mc.attention;
        let mut layers = [0usize; 2];
        let layer_kv = (mc.layers.iter())
            .map(|l| {
                let g = match l.kind {
                    LayerKind::Global => GLOBAL,
                    LayerKind::Sliding => SLIDING,
                };
                layers[g] += 1;
                (g, layers[g] - 1)
            })
            .collect();
        assert!(
            layers.iter().all(|&n| n > 0),
            "the executor runs a model with both layer kinds, global and sliding"
        );
        // Each group's name, role and window, its layers, its KV heads and their width.
        let sliding = |window: usize| AttentionKind::Sliding {
            window: window as u32,
        };
        let mut shapes = vec![
            (
                "global".to_string(),
                KvRole::Target,
                AttentionKind::Full,
                layers[GLOBAL],
                a.num_kv_heads,
                a.head_dim,
            ),
            (
                format!("sliding-{}", a.window),
                KvRole::Target,
                sliding(a.window),
                layers[SLIDING],
                a.num_kv_heads,
                a.head_dim,
            ),
        ];
        if let Some(d) = &drafter {
            // Every position the target runs, it runs at every layer, so the context is
            // whole wherever a target block is, and cached with it.
            let d = d.config();
            shapes.push((
                "drafter".to_string(),
                KvRole::Drafter,
                sliding(d.attention.window),
                d.layers,
                d.attention.num_kv_heads,
                d.attention.head_dim,
            ));
        }
        let kv_groups = (shapes.iter().cloned())
            .map(
                |(name, role, attention, layers, heads, head_dim)| KvGroupSpec {
                    name,
                    role,
                    attention,
                    num_layers: layers as u32,
                    num_kv_heads: heads as u32,
                    head_dim_qk: head_dim as u32,
                    head_dim_v: head_dim as u32,
                    num_blocks: match attention {
                        AttentionKind::Full => cfg.num_blocks,
                        AttentionKind::Sliding { .. } => cfg.window_blocks,
                    },
                    host_blocks: match attention {
                        AttentionKind::Full => cfg.host_blocks,
                        AttentionKind::Sliding { .. } => cfg.window_host_blocks,
                    },
                    ratio: 1,
                    device: 0,
                    coverage: Coverage::All,
                },
            )
            .collect();
        let spec = ModelSpec {
            vocab_size: mc.vocab_size as u32,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: cfg.block_size,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: cfg.draft_tokens,
            draft_steps: cfg.draft_steps.clone(),
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: 0,
            state: None,
        };
        spec.validate().expect("valid model spec");
        let width = spec.max_blocks_per_seq() as usize;
        let groups = (shapes.iter().zip(&spec.kv_groups).enumerate())
            .map(|(g, ((.., layers, heads, head_dim), group))| {
                let layout = GroupLayout {
                    num_layers: *layers,
                    num_kv_heads: *heads,
                    head_dim_qk: *head_dim,
                    head_dim_v: *head_dim,
                    tap_width: 0,
                    index_width: 0,
                };
                let blocks = group.num_blocks as usize;
                let pool = Pool::new(layout, cfg.block_size as usize, blocks);
                let slots = cfg.num_state_slots as usize;
                Group::new(g as u32, pool, group.host_blocks, slots, width)
            })
            .collect();
        Self {
            records: Mutex::new(Vec::new()),
            log: Log::default(),
            steps: 0,
            replace_drafts: None,
            drafter,
            model,
            spec,
            cfg,
            groups,
            layer_kv,
        }
    }

    /// The model.
    pub fn model(&self) -> &Arc<MuseModel> {
        &self.model
    }

    /// A testing aid: verify what `f` returns in place of the drafter's drafts.
    pub fn replace_drafts(&mut self, f: ReplaceDrafts) {
        self.replace_drafts = Some(f);
    }

    /// The configuration.
    pub fn config(&self) -> &MuseCpuExecutorConfig {
        &self.cfg
    }

    memory_inspection!();

    /// Whether a slot holds nothing of a sequence: its block tables are empty, and it has
    /// no other state.
    pub fn slot_state_is_zero(&self, slot: Slot) -> bool {
        self.groups.iter().all(|g| g.is_unmapped(slot))
    }

    /// Records kept since the last call (with [`MuseCpuExecutorConfig::record`]). Takes
    /// `&self` so a caller that only borrows the executor (through the engine) can drain
    /// them.
    pub fn take_records(&self) -> Vec<RowRecord> {
        std::mem::take(&mut *self.records.lock().expect("records lock"))
    }

    /// Checks that a stored row was written for `pos`.
    fn expect_tag(tag: Tag, slot: Slot, group: usize, pos: u32) {
        assert_eq!(
            tag.pos_plus_one,
            pos + 1,
            "slot {slot} group {group} position {pos}: read of zeroed or foreign KV"
        );
    }

    /// The token stored at every position `0..n`, read back through the slot's table.
    fn prefix_tokens(&self, slot: Slot, n: u32) -> Vec<u32> {
        let bs = self.cfg.block_size;
        let g = &self.groups[GLOBAL];
        (0..n)
            .map(|pos| {
                let block = g.block(slot, pos / bs, pos);
                let tag = g.pool.tag(block, 0, (pos % bs) as usize);
                Self::expect_tag(tag, slot, GLOBAL, pos);
                tag.token
            })
            .collect()
    }

    /// Writes each item's keys and values in one layer of a group through the tables.
    fn write_rows(&mut self, group: usize, index: usize, items: &[Item], k: &Matrix, v: &Matrix) {
        let bs = self.cfg.block_size;
        let paged = &mut self.groups[group];
        for (r, i) in items.iter().enumerate() {
            let block = paged.writable(i.slot, i.pos / bs, i.pos);
            let tag = Tag {
                pos_plus_one: i.pos + 1,
                token: i.token,
            };
            let at = (i.pos % bs) as usize;
            (paged.pool).write(block, index, at, tag, k.row(r), v.row(r));
        }
    }

    /// The drafter's whole block after `anchor`, the token at `p`.
    fn draft(&self, slot: Slot, p: u32, anchor: u32) -> Result<DraftBlock, ExecutorError> {
        let drafter = (self.drafter.as_ref()).expect("checked: an executor that drafts");
        let bs = self.cfg.block_size;
        let group = &self.groups[DRAFTER];
        let context = |layer: usize, pos: usize| {
            let pos = pos as u32;
            let block = group.block(slot, pos / bs, pos);
            let (k, v, tag) = group.pool.read(block, layer, (pos % bs) as usize);
            Self::expect_tag(tag, slot, DRAFTER, pos);
            (k, v)
        };
        let all = drafter.config().block_size - 1;
        let ids = self.spec.sampleable_vocab_size;
        (drafter.draft_at(&self.model, p as usize, &context, anchor, all, ids))
            .map_err(|e| ExecutorError(e.to_string()))
    }

    /// [`MuseModel::attention`] over paged KV: writes the rows' keys and values through
    /// the tables, then attends over what the tables map.
    fn paged_attention(
        &mut self,
        layer: usize,
        w: &AttentionWeights,
        x: &Matrix,
        items: &[Item],
    ) -> Matrix {
        let (group, index) = self.layer_kv[layer];
        let kind = self.model.config().layers[layer].kind;
        let model = self.model.clone();
        let a = &model.config().attention;
        let (d, nq, bs) = (a.head_dim, a.num_q_heads, self.cfg.block_size);
        let positions: Vec<usize> = items.iter().map(|i| i.pos as usize).collect();
        let rows = self.model.attention_rows(w, kind, x, &positions);
        self.write_rows(group, index, items, &rows.k, &rows.v);

        let paged = &self.groups[group];
        let attention = self.spec.kv_groups[group].attention;
        let mut y = Matrix::zeros(x.rows, nq * d);
        y.data
            .par_chunks_mut(nq * d)
            .zip(items.par_iter())
            .enumerate()
            .for_each(|(r, (out, i))| {
                let kv: Vec<(&[f32], &[f32])> = (attention.first_visible(i.pos)..=i.pos)
                    .map(|pos| {
                        let block = paged.block(i.slot, pos / bs, pos);
                        let (k, v, tag) = paged.pool.read(block, index, (pos % bs) as usize);
                        Self::expect_tag(tag, i.slot, group, pos);
                        (k, v)
                    })
                    .collect();
                for (g, out) in out.chunks_exact_mut(a.group() * d).enumerate() {
                    let of = g * d..(g + 1) * d;
                    let keys: Vec<&[f32]> = kv.iter().map(|(k, _)| &k[of.clone()]).collect();
                    let values: Vec<&[f32]> = kv.iter().map(|(_, v)| &v[of.clone()]).collect();
                    for (h, out) in out.chunks_exact_mut(d).enumerate() {
                        let h = g * a.group() + h;
                        (self.model).attend_head(&rows, r, h, &keys, &values, out);
                    }
                }
            });
        w.o_proj.apply(&y)
    }

    /// The model over the step's positions: the stream after the final norm. When
    /// drafting, the streams on the way become the drafter's context there.
    fn forward(&mut self, items: &[Item]) -> Result<Matrix, ExecutorError> {
        let model = self.model.clone();
        let tokens: Vec<u32> = items.iter().map(|i| i.token).collect();
        let err = |e: eidola_engine_model::Error| ExecutorError(e.to_string());
        let mut h = model.first_stream(&tokens).map_err(err)?;
        let drafter = self.drafter.clone();
        let taps = (drafter.as_ref()).map_or(&[][..], |d| &d.config().target_layers);
        let mut streams = vec![Matrix::zeros(0, 0); taps.len()];
        for (layer, w) in model.weights.layers.iter().enumerate() {
            h = model.layer_with(w, h, |x| {
                Ok::<_, ExecutorError>(self.paged_attention(layer, &w.attention, x, items))
            })?;
            for (kept, _) in (streams.iter_mut().zip(taps)).filter(|(_, l)| **l == layer) {
                *kept = h.clone();
            }
        }
        if let Some(d) = drafter {
            let positions: Vec<usize> = items.iter().map(|i| i.pos as usize).collect();
            let context = d.context_rows(&streams, &positions).map_err(err)?;
            for (layer, (k, v)) in context.iter().enumerate() {
                self.write_rows(DRAFTER, layer, items, k, v);
            }
        }
        Ok(model.final_norm(h))
    }
}

impl Maintained for MuseCpuExecutor {
    fn group(&self, group: u32) -> &dyn Tiered {
        &self.groups[group as usize]
    }

    fn group_mut(&mut self, group: u32) -> &mut dyn Tiered {
        &mut self.groups[group as usize]
    }

    fn reset_slot(&mut self, slot: Slot) {
        for g in &mut self.groups {
            g.unmap(slot);
        }
    }

    fn log(&mut self) -> Option<(&mut Log, u64)> {
        (self.cfg.record).then_some((&mut self.log, self.steps))
    }
}

impl Executor for MuseCpuExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        step.check(&self.spec)?;
        self.maintain(step);
        for u in &step.table_updates {
            self.groups[u.group as usize].set_table(u.slot, u.index, u.block);
        }

        // 1. Drafting, from the context earlier steps wrote.
        let mut blocks: Vec<Option<DraftBlock>> = vec![None; step.seqs.len()];
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); step.seqs.len()];
        for (row, e) in step.seqs.iter().enumerate() {
            if !e.sample || e.num_drafts == 0 {
                continue;
            }
            let p = e.context_len + e.num_tokens - 1;
            let host = &step.token_ids[e.token_start as usize..][..e.num_tokens as usize];
            assert_eq!(host.len(), 1, "a drafting row has one host token");
            let block = self.draft(e.slot, p, host[0])?;
            drafts[row] = seeded_path(&block, &e.sampling, u64::from(p) + 1);
            drafts[row].truncate(e.num_drafts as usize);
            if let Some(f) = &self.replace_drafts {
                let known = [&self.prefix_tokens(e.slot, p)[..], host].concat();
                drafts[row] = f(&known, &drafts[row]);
                assert_eq!(drafts[row].len(), e.num_drafts as usize);
            }
            blocks[row] = Some(block);
        }

        // 2. One target pass over the host tokens and the drafts.
        let items: Vec<Item> = (step.seqs.iter().zip(&drafts).enumerate())
            .flat_map(|(row, (e, drafts))| {
                let host = &step.token_ids[e.token_start as usize..][..e.num_tokens as usize];
                (e.context_len..)
                    .zip(host.iter().chain(drafts))
                    .map(move |(pos, &token)| Item {
                        row,
                        slot: e.slot,
                        pos,
                        token,
                    })
            })
            .collect();
        let normed = self.forward(&items)?;

        // 3. Logits where a token is chosen, and the choices.
        let chosen = |i: &Item| {
            let e = &step.seqs[i.row];
            e.sample && i.pos + 1 >= e.context_len + e.num_tokens
        };
        let wanted: Vec<usize> = (items.iter().enumerate())
            .filter(|(_, i)| self.cfg.record || chosen(i))
            .map(|(at, _)| at)
            .collect();
        let computed = self.model.logits(&normed.select_rows(&wanted));
        let mut logits = vec![PositionLogits::new(); step.seqs.len()];
        for (r, &at) in wanted.iter().enumerate() {
            logits[items[at].row].insert(items[at].pos, computed.row(r).to_vec());
        }
        let produced: Vec<Vec<u32>> = (step.seqs.iter().zip(&drafts).zip(&logits))
            .map(|((e, drafts), logits)| {
                let p = e.context_len + e.num_tokens - 1;
                match e.sample {
                    true => produce(&self.spec, &e.sampling, p, drafts, logits),
                    false => Vec::new(),
                }
            })
            .collect();
        let done = (step.seqs.iter().zip(&produced).zip(&logits)).map(|((e, produced), logits)| {
            (e.context_len + e.num_tokens - 1, &produced[..], logits)
        });
        let out = output(&self.spec, step, done);
        if self.cfg.record {
            let rows =
                (step.seqs.iter().zip(produced).zip(logits)).zip(drafts.into_iter().zip(blocks));
            for (((e, produced), logits), (drafts, block)) in rows {
                let end = e.context_len + e.num_tokens + drafts.len() as u32;
                let record = RowRecord {
                    slot: e.slot,
                    context_len: e.context_len,
                    num_tokens: e.num_tokens,
                    tokens: self.prefix_tokens(e.slot, end),
                    target_logits: logits.into_iter().collect(),
                    block,
                    drafts,
                    produced,
                    sampling: e.sampling,
                };
                self.records.get_mut().expect("records lock").push(record);
            }
        }
        Ok(out)
    }
}
