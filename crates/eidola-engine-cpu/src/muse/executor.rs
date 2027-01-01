//! [`MuseCpuExecutor`]: the serving core's [`Executor`] over the Muse reference numerics.

use std::sync::{Arc, Mutex};

use eidola_engine::executor::{Executor, ExecutorError, Slot, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{AttentionKind, Bucket, Coverage, KvGroupSpec, KvRole, ModelSpec};
use eidola_engine_model::Matrix;
use eidola_engine_model::muse::weights::AttentionWeights;
use eidola_engine_model::muse::{LayerKind, MuseModel};
use rayon::prelude::*;

use crate::maintenance::{Group, Log, Maintained, Tiered, memory_inspection};
use crate::page::Tag;
use crate::pool::{GroupLayout, Pool};
use crate::rows::{PositionLogits, output, produce};

/// The global layers' KV group, which holds every position.
const GLOBAL: usize = 0;
/// The sliding layers' KV group.
const SLIDING: usize = 1;

/// Executor configuration: memory geometry. The model fixes the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseCpuExecutorConfig {
    /// Positions per KV block (both groups).
    pub block_size: u32,
    /// Physical blocks of the global group, including the null block 0.
    pub num_blocks: u32,
    /// Physical blocks of the sliding group, including the null block 0. It only ever
    /// holds running sequences' live windows and the windows retained at hit points, so
    /// its count is its own: at the released 2,048-position window it is windows, not
    /// sequence lengths, that fill it.
    pub window_blocks: u32,
    /// Host-tier blocks per group for demoted idle prefix-cache entries, including the
    /// null block 0; 0 for no host tier. The host pools are locked into memory, and the
    /// executor refuses to start (panics) if that fails.
    pub host_blocks: u32,
    /// Per-sequence state rows.
    pub num_state_slots: u32,
    /// Longest sequence.
    pub max_model_len: u32,
    /// Captured step shapes, ascending.
    pub buckets: Vec<Bucket>,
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
    /// then this step's.
    pub tokens: Vec<u32>,
    /// Logits at every host position.
    pub target_logits: Vec<(u32, Vec<f32>)>,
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

/// The CPU reference executor for Muse Glimmer 1.5. It keeps no per-slot state beside the
/// block tables: a position's row reads nothing of the sequence but its KV.
pub struct MuseCpuExecutor {
    model: Arc<MuseModel>,
    spec: ModelSpec,
    cfg: MuseCpuExecutorConfig,
    /// [`GLOBAL`] and [`SLIDING`].
    groups: [Group<Pool>; 2],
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
    /// An executor over `model`. Panics if the configuration does not fit it, or if its
    /// layers are not of both kinds (a truncation may leave one).
    pub fn new(model: Arc<MuseModel>, cfg: MuseCpuExecutorConfig) -> Self {
        let mc = model.config();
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
        let window = a.window as u32;
        let kinds = [
            ("global".into(), AttentionKind::Full, cfg.num_blocks),
            (
                format!("sliding-{window}"),
                AttentionKind::Sliding { window },
                cfg.window_blocks,
            ),
        ];
        let kv_groups = (kinds.into_iter().zip(layers))
            .map(|((name, attention, num_blocks), layers)| KvGroupSpec {
                name,
                role: KvRole::Target,
                attention,
                num_layers: layers as u32,
                num_kv_heads: a.num_kv_heads as u32,
                head_dim_qk: a.head_dim as u32,
                head_dim_v: a.head_dim as u32,
                num_blocks,
                host_blocks: cfg.host_blocks,
                ratio: 1,
                device: 0,
                coverage: Coverage::All,
            })
            .collect();
        let spec = ModelSpec {
            vocab_size: mc.vocab_size as u32,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: cfg.block_size,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: 0,
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: 0,
            state: None,
        };
        spec.validate().expect("valid model spec");
        let width = spec.max_blocks_per_seq() as usize;
        let groups = [GLOBAL, SLIDING].map(|g| {
            let layout = GroupLayout {
                num_layers: layers[g],
                num_kv_heads: a.num_kv_heads,
                head_dim_qk: a.head_dim,
                head_dim_v: a.head_dim,
                tap_width: 0,
                index_width: 0,
            };
            let blocks = spec.kv_groups[g].num_blocks as usize;
            let pool = Pool::new(layout, cfg.block_size as usize, blocks);
            let slots = cfg.num_state_slots as usize;
            Group::new(g as u32, pool, cfg.host_blocks, slots, width)
        });
        Self {
            records: Mutex::new(Vec::new()),
            log: Log::default(),
            steps: 0,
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
        let a = &self.model.config().attention;
        let (d, nq, bs) = (a.head_dim, a.num_q_heads, self.cfg.block_size);
        let positions: Vec<usize> = items.iter().map(|i| i.pos as usize).collect();
        let rows = self.model.attention_rows(w, kind, x, &positions);
        let paged = &mut self.groups[group];
        for (r, i) in items.iter().enumerate() {
            let block = paged.writable(i.slot, i.pos / bs, i.pos);
            let tag = Tag {
                pos_plus_one: i.pos + 1,
                token: i.token,
            };
            let at = (i.pos % bs) as usize;
            (paged.pool).write(block, index, at, tag, rows.k.row(r), rows.v.row(r));
        }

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

    /// The model over the step's positions: the stream after the final norm.
    fn forward(&mut self, items: &[Item]) -> Result<Matrix, ExecutorError> {
        let model = self.model.clone();
        let tokens: Vec<u32> = items.iter().map(|i| i.token).collect();
        let mut h = (model.first_stream(&tokens)).map_err(|e| ExecutorError(e.to_string()))?;
        for (layer, w) in model.weights.layers.iter().enumerate() {
            h = model.layer_with(w, h, |x| {
                Ok::<_, ExecutorError>(self.paged_attention(layer, &w.attention, x, items))
            })?;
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

        let items: Vec<Item> = (step.seqs.iter().enumerate())
            .flat_map(|(row, e)| {
                let tokens = &step.token_ids[e.token_start as usize..][..e.num_tokens as usize];
                (e.context_len..)
                    .zip(tokens)
                    .map(move |(pos, &token)| Item {
                        row,
                        slot: e.slot,
                        pos,
                        token,
                    })
            })
            .collect();
        let normed = self.forward(&items)?;

        let last = |i: &Item| {
            let e = &step.seqs[i.row];
            i.pos + 1 == e.context_len + e.num_tokens
        };
        let wanted: Vec<usize> = (items.iter().enumerate())
            .filter(|(_, i)| self.cfg.record || (step.seqs[i.row].sample && last(i)))
            .map(|(at, _)| at)
            .collect();
        let computed = self.model.logits(&normed.select_rows(&wanted));
        let mut logits = vec![PositionLogits::new(); step.seqs.len()];
        for (r, &at) in wanted.iter().enumerate() {
            logits[items[at].row].insert(items[at].pos, computed.row(r).to_vec());
        }

        let produced: Vec<Vec<u32>> = (step.seqs.iter().zip(&logits))
            .map(|(e, logits)| {
                let p = e.context_len + e.num_tokens - 1;
                match e.sample {
                    true => produce(&self.spec, &e.sampling, p, &[], logits),
                    false => Vec::new(),
                }
            })
            .collect();
        let done = (step.seqs.iter().zip(&produced).zip(&logits)).map(|((e, produced), logits)| {
            (e.context_len + e.num_tokens - 1, &produced[..], logits)
        });
        let out = output(&self.spec, step, done);
        if self.cfg.record {
            for ((e, produced), logits) in step.seqs.iter().zip(produced).zip(logits) {
                let record = RowRecord {
                    slot: e.slot,
                    context_len: e.context_len,
                    num_tokens: e.num_tokens,
                    tokens: self.prefix_tokens(e.slot, e.context_len + e.num_tokens),
                    target_logits: logits.into_iter().collect(),
                    produced,
                    sampling: e.sampling,
                };
                self.records.get_mut().expect("records lock").push(record);
            }
        }
        Ok(out)
    }
}
