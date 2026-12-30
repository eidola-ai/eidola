//! [`Qwen4CpuExecutor`]: the serving core's [`Executor`] for Qwen4 over the model crate's
//! reference numerics.
//!
//! Every computation is the model crate's: the residual mixers (`mixer::mix`,
//! `mixer::combine`), the n-gram injection (`ngram::row_ids`, `ngram::inject`), the
//! DeltaNet's per-token core (`deltanet::token_core`, and its state's part
//! `deltanet::token_state` where no output is needed) and its projections, the sparse
//! attention and its indexer (`attention::attention_mix_with_index`, over the KV and indexer keys read
//! from the pages), the mixture of experts (`moe::moe`), the final mixer and the head. The
//! executor only decides what runs where, and keeps what the seam says it keeps.
//!
//! **One pass over a step's rows.** Every row-wise operation (the mixers, the
//! projections, the head) runs once over every row of the step's target pass; the
//! recurrences, the injection's convolution and the attention run over each sequence's
//! own state and KV. The mixture of experts takes every row of the pass at once, grouped
//! by expert: each row's experts and their sum are its own (activations quantised per
//! row, the weighted outputs summed in the row's router-rank order), so a row's bits do
//! not depend on which rows share its experts.
//!
//! **KV pages.** A target row (per attention layer) holds the rotated keys and the values
//! of its position, then `X = [raw indexer key | compressed key]`: the indexer's raw key
//! at that position, and, in the row of a group's last position, that group's compressed
//! key (zeros elsewhere). A query's open group is read back from the raw keys, so no slot
//! holds it, and a row's indexer state is a function of the tokens it covers. A block
//! size that is a multiple of the indexer's group keeps every group inside one block.
//!
//! **Drafter rows.** The drafter's row at position `s` (`s >= 1`) consumes the token at
//! `s` and the target's four streams at `s - 1` (before the final mixer), attends with
//! RoPE position `s - 1`, and writes its KV at `s`: the model's MTP row `s - 1`. Its
//! indexer groups are the model's (rows `4g ..`), so a group's compressed key sits in
//! the row at slot `4g + 4`, and its raw keys in the rows before; both are functions of
//! the tokens up to that row. A drafter block's boundary tap is the target's four streams
//! at the block's last position.
//!
//! **The draft chain** after the last host position `p` is the drafter's row at `p`
//! (draft 1), then the same layer recursing on its own output streams in a copy of its
//! state, each step consuming the draft before it; accepted drafts' rows are rewritten
//! from the target's streams in the same step. The first draft, for `p + 1`, is the
//! shared-draw proposal there (`sampling::propose`): the drafter's distribution under the
//! request's parameters, drawn with the uniform the target's sample at `p + 1` uses
//! (greedy requests: the argmax). The chain's deeper drafts are the drafter's argmax: its
//! later steps run on its own streams, further from the target, where its argmax is
//! accepted more often than its shared draw.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use eidola_engine::executor::{
    Executor, ExecutorError, Maintenance, SeqEntry, Slot, StateRow, StateWrite, StepInput,
    StepOutput,
};
use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine::spec::{
    AttentionKind, Bucket, Coverage, KvGroupSpec, KvRole, ModelSpec, NULL_BLOCK, NULL_STATE,
    StateGroupSpec, StateSpec,
};
use eidola_engine_model::Matrix;
use eidola_engine_model::attention::inv_freq_of;
use eidola_engine_model::deltanet::{token_core, token_state};
use eidola_engine_model::linear::{linear_bf16_dense, linear_bf16_rows};
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_engine_model::qwen4::attention::{AttentionState, Geometry, attention_mix_with_index};
use eidola_engine_model::qwen4::config::LayerKind;
use eidola_engine_model::qwen4::deltanet::DeltaNetWeights;
use eidola_engine_model::qwen4::mixer::{combine, mix};
use eidola_engine_model::qwen4::moe::moe;
use eidola_engine_model::qwen4::ngram::{
    InjectWeights, NgramState, advance_context, inject, row_ids,
};
use eidola_engine_model::qwen4::norm::zrms;
use eidola_engine_model::qwen4::weights::{BlockWeights, NgramWeights};
use eidola_engine_model::rounding::bf16_round;

use crate::page::{PageBuf, Tag};
use crate::pool::{GroupLayout, Pool};
use crate::qwen4::state::{Layout, Qwen4State, TailEntry};
use crate::state::{SlotTail, StatePool};

/// KV group of the target's attention layers.
const TARGET: usize = 0;
/// KV group of the drafter's layer, when drafting.
const DRAFTER: usize = 1;

/// Executor configuration: memory geometry and drafting. The model fixes the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4CpuExecutorConfig {
    /// Positions per KV block, and the boundaries the state is stored at; a multiple of
    /// the indexer's group.
    pub block_size: u32,
    /// Physical blocks per KV group, including the null block 0.
    pub num_blocks: u32,
    /// Host-tier blocks per KV group, including the null block 0; 0 for no host tier
    /// (then `host_state_buffers` is 0 too). Host pools are locked into memory, and the
    /// executor refuses to start (panics) if that fails.
    pub host_blocks: u32,
    /// State buffers, including the reserved zero state 0.
    pub state_buffers: u32,
    /// Host-tier state buffers, including a reserved buffer 0.
    pub host_state_buffers: u32,
    /// Per-sequence state rows.
    pub num_state_slots: u32,
    /// Longest sequence.
    pub max_model_len: u32,
    /// Captured step shapes, ascending.
    pub buckets: Vec<Bucket>,
    /// Drafted tokens per step (`k`), all from the model's one MTP layer recursing on its
    /// own output; 0 disables drafting and the drafter's KV group.
    pub draft_tokens: u32,
    /// Token ids the model may emit; the head's rows past it take no part in sampling,
    /// drafting or acceptance.
    pub sampleable_vocab_size: u32,
    /// Testing aid: compute logits at every computed position, keep a
    /// [`Qwen4RowRecord`] of every row and every stored state, and log every maintenance
    /// operation. Nothing drains the logs, so a serving executor leaves this off.
    pub record: bool,
}

/// Everything one row of one step computed, for checking against the dense oracle.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4RowRecord {
    pub slot: Slot,
    /// Positions already in KV before the step.
    pub context_len: u32,
    pub num_tokens: u32,
    /// Tokens at positions `0 ..= p + k`: the prefix read back through the block tables,
    /// the host tokens, then the drafts.
    pub tokens: Vec<u32>,
    /// Target logits by position: every host position and every drafted one.
    pub target_logits: Vec<(u32, Vec<f32>)>,
    /// The drafter's canonical rows' logits by position.
    pub drafter_logits: Vec<(u32, Vec<f32>)>,
    /// The draft chain's logits, one row per draft: the logits each was drawn from.
    pub chain_logits: Vec<Vec<f32>>,
    pub drafts: Vec<u32>,
    pub produced: Vec<u32>,
    pub sampling: SamplingParams,
}

/// A state the executor stored (with [`Qwen4CpuExecutorConfig::record`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4StoredState {
    pub slot: Slot,
    pub len: u32,
    /// The tokens before `len`, read back through the slot's block tables.
    pub tokens: Vec<u32>,
    pub state: Qwen4State,
}

/// Per-slot model state: the target's four streams at the positions the slot's last row
/// ended on (its last host token and its drafts), which the drafter's next row continues
/// from, each with its position plus one. Allocated once and overwritten in place;
/// `ResetSlot` zeroes it.
struct Hiddens {
    data: PageBuf<f32>,
    tags: PageBuf<u32>,
    width: usize,
}

impl Hiddens {
    fn new(rows: usize, width: usize) -> Self {
        Self {
            data: PageBuf::zeroed(rows * width),
            tags: PageBuf::zeroed(rows),
            width,
        }
    }

    fn set(&mut self, rows: &[(u32, Vec<f32>)]) {
        self.data.fill(0.0);
        self.tags.fill(0);
        for (i, (pos, h)) in rows.iter().enumerate() {
            self.data[i * self.width..(i + 1) * self.width].copy_from_slice(h);
            self.tags[i] = pos + 1;
        }
    }

    fn get(&self, pos: u32) -> Option<Vec<f32>> {
        let i = self.tags.iter().position(|&t| t == pos + 1)?;
        Some(self.data[i * self.width..(i + 1) * self.width].to_vec())
    }

    fn reset(&mut self) {
        self.data.fill(0.0);
        self.tags.fill(0);
    }

    fn is_zero(&self) -> bool {
        self.data.iter().all(|x| x.to_bits() == 0) && self.tags.iter().all(|&t| t == 0)
    }
}

/// The CPU executor for Qwen4.
pub struct Qwen4CpuExecutor {
    model: Arc<Qwen4Model>,
    cfg: Qwen4CpuExecutorConfig,
    spec: ModelSpec,
    layout: Layout,
    inv_freq: Vec<f32>,
    /// Model layer indices of the DeltaNet layers.
    deltanet: Vec<usize>,
    pools: Vec<Pool>,
    host_pools: Vec<Pool>,
    states: StatePool,
    host_states: Option<StatePool>,
    /// `[slot][group][logical block]`.
    tables: Vec<Vec<Vec<u32>>>,
    tails: Vec<SlotTail>,
    /// Per slot (buffer `slot`), the state where its last row's host tokens ended.
    live: StatePool,
    hiddens: Vec<Hiddens>,
    steps: u64,
    zero_log: Vec<(u64, u32, u32)>,
    crypt_log: Vec<(u64, u32, u32, bool)>,
    transfer_log: Vec<(u64, u32, u32, u32, bool)>,
    host_zero_log: Vec<(u64, u32, u32)>,
    records: Mutex<Vec<Qwen4RowRecord>>,
    stored: Mutex<Vec<Qwen4StoredState>>,
}

impl std::fmt::Debug for Qwen4CpuExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4CpuExecutor")
            .field("cfg", &self.cfg)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

/// One sequence of the target's pass ([`Qwen4CpuExecutor::target`]): its tokens at
/// positions `start..`, the n-gram hash's context before `start`, the state at `start`
/// (advanced in place), the boundaries whose states it stores, and where those go.
struct Pass<'a> {
    slot: Slot,
    start: u32,
    toks: &'a [u32],
    context: Vec<u32>,
    state: &'a mut Qwen4State,
    writes: &'a [u32],
    snaps: &'a mut BTreeMap<u32, Qwen4State>,
}

/// A row between its fold and the target's pass.
struct Prepared {
    row: Row,
    write_lens: Vec<u32>,
    kept: Vec<TailEntry>,
    state: Qwen4State,
    snaps: BTreeMap<u32, Qwen4State>,
}

/// What one row carries through a step.
struct Row {
    slot: Slot,
    c: u32,
    /// The last host position.
    p: u32,
    k: u32,
    sample: bool,
    params: SamplingParams,
    toks: Vec<u32>,
    /// The n-gram hash's context before `c`: the ids at `c - 2 ..`, the reset token
    /// before the sequence's start.
    context: Vec<u32>,
    base: StateRow,
    writes: Vec<StateWrite>,
    drafts: Vec<u32>,
    produced: Vec<u32>,
    target_logits: BTreeMap<u32, Vec<f32>>,
    drafter_logits: Vec<(u32, Vec<f32>)>,
    chain_logits: Vec<Vec<f32>>,
}

impl Qwen4CpuExecutor {
    /// An executor over `model`. Panics on a configuration the model cannot run.
    pub fn new(model: Arc<Qwen4Model>, cfg: Qwen4CpuExecutorConfig) -> Self {
        let c = model.config().clone();
        let deltanet: Vec<usize> = (0..c.layers.len())
            .filter(|&l| c.layers[l].kind == LayerKind::DeltaNet)
            .collect();
        let attention = c
            .layers
            .iter()
            .filter(|l| l.kind == LayerKind::Attention)
            .count();
        let injections = c.layers.iter().filter(|l| l.ngram.is_some()).count();
        assert!(
            !deltanet.is_empty() && attention > 0,
            "the executor runs a model with both layer kinds: its recurrent state is the \
             DeltaNet layers' and its tokens are read back from the attention layers' row tags"
        );
        assert!(
            injections == 0 || c.ngram.conv_history() > 0,
            "an n-gram injection keeps a convolution history"
        );
        let group = c.indexer.group as u32;
        assert!(
            cfg.block_size.is_multiple_of(group),
            "the block size {} is a multiple of the indexer's group {group}",
            cfg.block_size
        );
        let a = &c.attention;
        let k = cfg.draft_tokens;
        // Every draft depth runs MTP layer 0: a model of more layers would draft
        // without the rest.
        let mtp_layers = model.weights.mtp.len();
        assert!(
            k == 0 || mtp_layers != 0,
            "drafting needs the model's MTP layer"
        );
        assert!(
            k == 0 || mtp_layers == 1,
            "drafting runs one MTP layer, and the model has {mtp_layers}"
        );
        let layout = |layers: usize, tap: usize| GroupLayout {
            num_layers: layers,
            num_kv_heads: a.num_kv_heads,
            head_dim_qk: a.head_dim,
            head_dim_v: a.head_dim,
            tap_width: tap,
            index_width: 2 * c.indexer.head_dim,
        };
        let mut layouts = vec![layout(attention, 0)];
        if k > 0 {
            layouts.push(layout(1, c.stream_width()));
        }
        let bs = cfg.block_size as usize;
        let pools: Vec<Pool> = layouts
            .iter()
            .map(|l| Pool::new(l.clone(), bs, cfg.num_blocks as usize))
            .collect();
        let tiered = cfg.host_blocks > 0;
        assert_eq!(
            tiered,
            cfg.host_state_buffers > 0,
            "a host tier for the KV and the state alike, or for neither"
        );
        let host_pools: Vec<Pool> = if tiered {
            layouts
                .iter()
                .map(|l| {
                    let mut p = Pool::new(l.clone(), bs, cfg.host_blocks as usize);
                    p.lock().unwrap_or_else(|e| refuse_lock(e));
                    p
                })
                .collect()
        } else {
            Vec::new()
        };
        let state_layout = Layout::new(&c, deltanet.len(), injections);
        let floats = state_layout.buffer_floats();
        let states = StatePool::new(floats, cfg.state_buffers as usize);
        let host_states = tiered.then(|| {
            let mut p = StatePool::new(floats, cfg.host_state_buffers as usize);
            p.lock().unwrap_or_else(|e| refuse_lock(e));
            p
        });
        let kv_group = |name: &str, role, layers: usize| KvGroupSpec {
            name: name.into(),
            role,
            attention: AttentionKind::Full,
            num_layers: layers as u32,
            num_kv_heads: a.num_kv_heads as u32,
            head_dim_qk: a.head_dim as u32,
            head_dim_v: a.head_dim as u32,
            num_blocks: cfg.num_blocks,
            host_blocks: cfg.host_blocks,
            ratio: 1,
            device: 0,
            coverage: Coverage::All,
        };
        let mut kv_groups = vec![kv_group("attention", KvRole::Target, attention)];
        if k > 0 {
            kv_groups.push(kv_group("mtp", KvRole::Drafter, 1));
        }
        let mut state_groups = vec![StateGroupSpec {
            name: "deltanet".into(),
            num_layers: deltanet.len() as u32,
            device: 0,
            image_bytes: (state_layout.deltanet_floats() * 4 + 4) as u64,
        }];
        if injections > 0 {
            state_groups.push(StateGroupSpec {
                name: "ngram".into(),
                num_layers: injections as u32,
                device: 0,
                image_bytes: (state_layout.ngram_floats() * 4) as u64,
            });
        }
        let tail_positions = cfg.block_size - 1 + k;
        let spec = ModelSpec {
            vocab_size: c.vocab_size as u32,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: cfg.block_size,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: k,
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: if injections > 0 {
                c.ngram.context() as u32
            } else {
                0
            },
            state: Some(StateSpec {
                groups: state_groups,
                num_buffers: cfg.state_buffers,
                host_buffers: cfg.host_state_buffers,
                tail_positions,
            }),
        };
        spec.validate().expect("a valid spec");
        let slots = cfg.num_state_slots as usize;
        let width = spec.max_blocks_per_seq() as usize;
        let tail_floats = state_layout.tail_floats();
        Self {
            tables: vec![vec![vec![NULL_BLOCK; width]; layouts.len()]; slots],
            tails: (0..slots)
                .map(|_| SlotTail::new(tail_floats, tail_positions as usize))
                .collect(),
            live: StatePool::new(floats, slots),
            hiddens: (0..slots)
                .map(|_| Hiddens::new(k as usize + 1, c.stream_width()))
                .collect(),
            inv_freq: inv_freq_of(a.rope_theta, a.rotary_dim),
            layout: state_layout,
            model,
            cfg,
            spec,
            deltanet,
            pools,
            host_pools,
            states,
            host_states,
            steps: 0,
            zero_log: Vec::new(),
            crypt_log: Vec::new(),
            transfer_log: Vec::new(),
            host_zero_log: Vec::new(),
            records: Mutex::new(Vec::new()),
            stored: Mutex::new(Vec::new()),
        }
    }

    pub fn model(&self) -> &Arc<Qwen4Model> {
        &self.model
    }

    pub fn config(&self) -> &Qwen4CpuExecutorConfig {
        &self.cfg
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The pool index maintenance names the state pool by.
    fn state_pool(&self) -> u32 {
        self.pools.len() as u32
    }

    /// Every zero executed while recording, as `(step, group, block)`.
    pub fn zero_log(&self) -> &[(u64, u32, u32)] {
        &self.zero_log
    }

    /// Every encrypt (`true`) or decrypt executed while recording.
    pub fn crypt_log(&self) -> &[(u64, u32, u32, bool)] {
        &self.crypt_log
    }

    /// Every demote (`true`) or promote executed while recording, as
    /// `(step, group, block, host, demote)`.
    pub fn transfer_log(&self) -> &[(u64, u32, u32, u32, bool)] {
        &self.transfer_log
    }

    /// Every host zero executed while recording, as `(step, group, host)`.
    pub fn host_zero_log(&self) -> &[(u64, u32, u32)] {
        &self.host_zero_log
    }

    pub fn block_is_zero(&self, group: u32, block: u32) -> bool {
        if group == self.state_pool() {
            return self.states.is_zero(block);
        }
        self.pools[group as usize].block_is_zero(block)
    }

    pub fn block_is_encrypted(&self, group: u32, block: u32) -> bool {
        if group == self.state_pool() {
            return self.states.is_encrypted(block);
        }
        self.pools[group as usize].is_encrypted(block)
    }

    /// A block's (or state buffer's) image as words, in its cipher's order.
    pub fn block_image(&self, group: u32, block: u32) -> Vec<u32> {
        if group == self.state_pool() {
            return self.states.image(block);
        }
        self.pools[group as usize].image(block)
    }

    fn host_states(&self) -> &StatePool {
        self.host_states.as_ref().expect("a host tier")
    }

    pub fn host_block_image(&self, group: u32, host: u32) -> Vec<u32> {
        if group == self.state_pool() {
            return self.host_states().image(host);
        }
        self.host_pools[group as usize].image(host)
    }

    pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
        if group == self.state_pool() {
            return self.host_states().is_zero(host);
        }
        self.host_pools[group as usize].block_is_zero(host)
    }

    pub fn host_block_is_encrypted(&self, group: u32, host: u32) -> bool {
        if group == self.state_pool() {
            return self.host_states().is_encrypted(host);
        }
        self.host_pools[group as usize].is_encrypted(host)
    }

    /// Whether a slot holds no per-sequence state: no block mapped, no base, no tail and
    /// no drafter state.
    pub fn slot_state_is_zero(&self, slot: Slot) -> bool {
        let s = slot as usize;
        self.tables[s].iter().flatten().all(|&b| b == NULL_BLOCK)
            && self.tails[s].is_zero()
            && self.live.is_zero(slot)
            && self.hiddens[s].is_zero()
    }

    /// Rows recorded since the last call.
    pub fn take_records(&self) -> Vec<Qwen4RowRecord> {
        std::mem::take(&mut *self.records.lock().expect("records lock"))
    }

    /// States stored since the last call.
    pub fn take_stored(&self) -> Vec<Qwen4StoredState> {
        std::mem::take(&mut *self.stored.lock().expect("stored lock"))
    }

    /// Bytes one KV block of `group` takes, and one state buffer.
    pub fn block_bytes(&self, group: u32) -> usize {
        if group == self.state_pool() {
            return self.states.buffer_bytes();
        }
        self.pools[group as usize].block_bytes()
    }

    /// The floats of a state buffer that hold the n-gram injections' part (tests): their
    /// offset and length in the image.
    pub fn ngram_part(&self) -> std::ops::Range<usize> {
        let at = self.layout.deltanet_floats();
        at..at + self.layout.ngram_floats()
    }

    fn geometry(&self) -> Geometry<'_> {
        let c = self.model.config();
        Geometry {
            attention: &c.attention,
            indexer: &c.indexer,
            inv_freq: &self.inv_freq,
            eps: c.rms_norm_eps,
        }
    }

    fn set_table(&mut self, slot: Slot, group: u32, index: u32, block: u32) {
        assert!(
            (group as usize) < self.pools.len(),
            "a table update names group {group}, which pages no KV"
        );
        self.tables[slot as usize][group as usize][index as usize] = block;
    }

    fn reset_slot(&mut self, slot: Slot) {
        let s = slot as usize;
        for g in &mut self.tables[s] {
            g.fill(NULL_BLOCK);
        }
        self.tails[s].reset();
        self.live.zero(slot);
        self.hiddens[s].reset();
    }

    fn block_of(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        let b = self.tables[slot as usize][group][(pos / self.cfg.block_size) as usize];
        assert_ne!(
            b, NULL_BLOCK,
            "slot {slot} group {group} position {pos}: unmapped block"
        );
        b
    }

    /// A block this slot may write: mapped exclusively at `(slot, pos / block_size)`
    /// within `group`.
    fn writable_block(&self, slot: Slot, group: usize, pos: u32) -> u32 {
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
        #[cfg(debug_assertions)]
        crate::pool::assert_exclusive_mapping(&self.tables, slot as usize, group, idx);
        b
    }

    /// Tokens at positions `0..n`, read back from the target group's row tags.
    fn prefix_tokens(&self, slot: Slot, n: u32) -> Vec<u32> {
        let bs = self.cfg.block_size;
        (0..n)
            .map(|pos| {
                let b = self.block_of(slot, TARGET, pos);
                let tag = self.pools[TARGET].tag(b, 0, (pos % bs) as usize);
                assert_eq!(tag.pos_plus_one, pos + 1, "slot {slot}: tag at {pos}");
                tag.token
            })
            .collect()
    }

    /// Layer `layer`'s state of group `group` over entries `0..n`, entry `e` at position
    /// `first + e`: keys, values, the complete groups' compressed keys and the open
    /// group's raw keys, read from the slot's pages, checking each row's tag.
    fn gather(&self, slot: Slot, group: usize, layer: usize, first: u32, n: u32) -> AttentionState {
        let bs = self.cfg.block_size;
        let ix = &self.model.config().indexer;
        let (ihd, g) = (ix.head_dim, ix.group as u32);
        let mut st = AttentionState::default();
        let at = |e: u32| {
            let pos = first + e;
            (self.block_of(slot, group, pos), (pos % bs) as usize, pos)
        };
        for e in 0..n {
            let (b, off, pos) = at(e);
            let (k, v, tag) = self.pools[group].read(b, layer, off);
            assert_eq!(
                tag.pos_plus_one,
                pos + 1,
                "slot {slot} group {group} layer {layer} position {pos}: read of KV that \
                 was never written, zeroed, encrypted or foreign"
            );
            st.keys.extend_from_slice(k);
            st.values.extend_from_slice(v);
        }
        let complete = n / g;
        for gi in 0..complete {
            let (b, off, _) = at(gi * g + g - 1);
            st.index_keys
                .extend_from_slice(&self.pools[group].read_index(b, layer, off)[ihd..]);
        }
        for e in complete * g..n {
            let (b, off, _) = at(e);
            st.open_group
                .extend_from_slice(&self.pools[group].read_index(b, layer, off)[..ihd]);
        }
        st
    }

    /// Stores `st`'s entries `from..from + tokens.len()` at positions `first + e` of layer
    /// `layer`, tagged with `tokens`; `raw` holds those rows' indexer projections.
    #[allow(clippy::too_many_arguments)]
    fn scatter(
        &mut self,
        slot: Slot,
        group: usize,
        layer: usize,
        first: u32,
        st: &AttentionState,
        from: usize,
        tokens: &[u32],
        raw: &Matrix,
    ) {
        let bs = self.cfg.block_size;
        let c = self.model.config();
        let (ihd, inh, g) = (c.indexer.head_dim, c.indexer.num_heads, c.indexer.group);
        let w = self.pools[group].layout.k_width();
        let mut x = vec![0.0f32; 2 * ihd];
        for (i, &token) in tokens.iter().enumerate() {
            let e = from + i;
            let pos = first + e as u32;
            let b = self.writable_block(slot, group, pos);
            let off = (pos % bs) as usize;
            self.pools[group].write(
                b,
                layer,
                off,
                Tag {
                    pos_plus_one: pos + 1,
                    token,
                },
                &st.keys[e * w..(e + 1) * w],
                &st.values[e * w..(e + 1) * w],
            );
            x.fill(0.0);
            x[..ihd].copy_from_slice(&raw.row(i)[inh * ihd..(inh + 1) * ihd]);
            if (e + 1).is_multiple_of(g) {
                let gi = (e + 1) / g - 1;
                x[ihd..].copy_from_slice(&st.index_keys[gi * ihd..(gi + 1) * ihd]);
            }
            self.pools[group].write_index(b, layer, off, &x);
        }
    }

    fn deltanet_weights(&self, l: usize) -> &DeltaNetWeights {
        match &self.model.weights.layers[l].block {
            BlockWeights::DeltaNet(w) => w,
            BlockWeights::Attention(_) => panic!("layer {l} is an attention layer"),
        }
    }

    /// The state at `len` for `slot`: its base, folded over its tail.
    fn fold(&self, slot: Slot, len: u32) -> Qwen4State {
        let tail = &self.tails[slot as usize];
        let (base, base_len) = tail.base.expect("a slot with a base");
        assert!(
            len >= base_len && (len - base_len) as usize <= tail.len(),
            "slot {slot}: a fold to {len} over positions the slot never kept (base {base_len}, \
             {} kept)",
            tail.len()
        );
        let mut state = self.load_base(base, base_len);
        for pos in base_len..len {
            self.advance(&mut state, &self.layout.unpack_entry(tail.entry(pos)));
        }
        state
    }

    fn load_base(&self, base: u32, base_len: u32) -> Qwen4State {
        if base == NULL_STATE {
            assert_eq!(
                base_len, 0,
                "the zero state named as the state at {base_len}"
            );
            return self.layout.zero_state();
        }
        self.layout.unpack(self.states.read(base, base_len))
    }

    /// One position through every part's recurrence, from its kept inputs: the state's part
    /// of the model's per-token DeltaNet core (no output is needed), and the injection's
    /// convolution history shifted by the position's input.
    fn advance(&self, state: &mut Qwen4State, entry: &TailEntry) {
        let c = self.model.config();
        for (di, (s, (mixed, a, b))) in state.deltanet.iter_mut().zip(&entry.deltanet).enumerate() {
            let w = self.deltanet_weights(self.deltanet[di]);
            token_state(&c.deltanet, s, mixed, a, b, &w.core(c.rms_norm_eps));
        }
        for (h, n) in state.ngram.iter_mut().zip(&entry.ngram) {
            self.layout.push_ngram(h, n);
        }
    }

    /// Stores the state at `len` into `buffer`.
    fn store(&mut self, slot: Slot, buffer: u32, len: u32, state: &Qwen4State) {
        let layout = &self.layout;
        self.states.write(buffer, len, |d| layout.pack(state, d));
        if self.cfg.record {
            let tokens = self.prefix_tokens(slot, len);
            self.stored
                .lock()
                .expect("stored lock")
                .push(Qwen4StoredState {
                    slot,
                    len,
                    tokens,
                    state: state.clone(),
                });
        }
    }

    /// The n-gram injection `ni` (weights `w`) over every pass's rows of `h`: the table
    /// rows and their projections over every row at once, then each pass's gate and
    /// convolution over its own history, keeping each row's convolution input.
    fn ngram(
        &self,
        w: &NgramWeights,
        ni: usize,
        passes: &mut [Pass<'_>],
        h: &mut Matrix,
        inputs: &mut [Vec<TailEntry>],
    ) {
        let c = self.model.config();
        let spec = &c.ngram;
        let hd = spec.head_dim();
        let mut e = Matrix::zeros(h.rows, spec.embed_dim);
        let mut r = 0;
        for p in passes.iter() {
            let mut ctx = p.context.clone();
            for &t in p.toks {
                let ids = row_ids(spec, &w.layout, &w.multipliers, &ctx, t);
                for (head, &id) in ids.iter().enumerate() {
                    w.table
                        .row_into(id, &mut e.row_mut(r)[head * hd..(head + 1) * hd]);
                }
                advance_context(&mut ctx, t);
                r += 1;
            }
        }
        let key = linear_bf16_rows(&e, &w.key_proj);
        let value = linear_bf16_rows(&e, &w.value_proj);
        let iw = InjectWeights {
            hidden: c.hidden_size,
            eps: c.rms_norm_eps,
            norm_key: &w.norm_key,
            norm_query: &w.norm_query,
            norm_conv: &w.norm_conv,
            conv: &w.conv,
        };
        let width = c.stream_width();
        let hist = spec.conv_history();
        let mut r = 0;
        for (p, kept) in passes.iter_mut().zip(inputs) {
            let mut st = NgramState {
                context: p.context.clone(),
                conv: std::mem::take(&mut p.state.ngram[ni]),
            };
            for (j, kept) in kept.iter_mut().enumerate() {
                inject(spec, &iw, &mut st, key.row(r), value.row(r), h.row_mut(r));
                kept.ngram.push(st.conv[(hist - 1) * width..].to_vec());
                let len = p.start + j as u32 + 1;
                if p.writes.contains(&len) {
                    p.snaps.entry(len).or_default().ngram.push(st.conv.clone());
                }
                r += 1;
            }
            p.state.ngram[ni] = st.conv;
        }
    }

    /// The target over each pass's tokens at its positions `start..`: every layer, from
    /// the pass's state, writing the attention layers' KV and indexer keys into its
    /// slot's pages. Returns, per pass, the four streams before the final mixer and, per
    /// position, its recurrence inputs; its `snaps` gets the states at each boundary in
    /// its `writes` the rows pass.
    fn target(
        &mut self,
        passes: &mut [Pass<'_>],
    ) -> Result<Vec<(Matrix, Vec<TailEntry>)>, ExecutorError> {
        let model = self.model.clone();
        let c = model.config();
        let (hid, eps) = (c.hidden_size, c.rms_norm_eps);
        let toks: Vec<u32> = passes.iter().flat_map(|p| p.toks.iter().copied()).collect();
        let mut h = model.streams_of(&toks).map_err(err)?;
        let mut inputs: Vec<Vec<TailEntry>> = passes
            .iter()
            .map(|p| vec![TailEntry::default(); p.toks.len()])
            .collect();
        let (mut di, mut ai, mut ni) = (0, 0, 0);
        for (l, lw) in model.weights.layers.iter().enumerate() {
            if let Some(nw) = &lw.ngram {
                self.ngram(nw, ni, passes, &mut h, &mut inputs);
                ni += 1;
            }
            let m = mix(&lw.attn_mixer, &h, hid, eps);
            let y = match (c.layers[l].kind, &lw.block) {
                (LayerKind::DeltaNet, BlockWeights::DeltaNet(dw)) => {
                    // The model's DeltaNet layer, its projections kept for the tail.
                    let mixed = linear_bf16_rows(&m.x, &dw.in_proj_qkv);
                    let z = linear_bf16_rows(&m.x, &dw.in_proj_z);
                    let b = linear_bf16_dense(&m.x, &dw.in_proj_b);
                    let a = linear_bf16_dense(&m.x, &dw.in_proj_a);
                    let core = dw.core(eps);
                    let mut o = Matrix::zeros(toks.len(), c.deltanet.value_dim());
                    let mut r = 0;
                    for (pass, kept) in passes.iter_mut().zip(&mut inputs) {
                        for (j, kept) in kept.iter_mut().enumerate() {
                            let out = token_core(
                                &c.deltanet,
                                &mut pass.state.deltanet[di],
                                mixed.row(r),
                                z.row(r),
                                a.row(r),
                                b.row(r),
                                &core,
                            );
                            o.row_mut(r).copy_from_slice(&out);
                            kept.deltanet.push((
                                mixed.row(r).to_vec(),
                                a.row(r).to_vec(),
                                b.row(r).to_vec(),
                            ));
                            let len = pass.start + j as u32 + 1;
                            if pass.writes.contains(&len) {
                                pass.snaps
                                    .entry(len)
                                    .or_default()
                                    .deltanet
                                    .push(pass.state.deltanet[di].clone());
                            }
                            r += 1;
                        }
                    }
                    di += 1;
                    linear_bf16_rows(&o, &dw.out_proj)
                }
                (LayerKind::Attention, BlockWeights::Attention(aw)) => {
                    // The model's sparse attention over each pass's KV and indexer keys,
                    // gathered from its pages.
                    let mut y = Matrix::zeros(toks.len(), hid);
                    let mut r = 0;
                    for p in passes.iter() {
                        let rows: Vec<usize> = (r..r + p.toks.len()).collect();
                        let x = m.x.select_rows(&rows);
                        let mut st = self.gather(p.slot, TARGET, ai, 0, p.start);
                        let (yp, _, raw) = attention_mix_with_index(
                            &self.geometry(),
                            aw,
                            &mut st,
                            &x,
                            p.start as usize,
                        );
                        self.scatter(p.slot, TARGET, ai, 0, &st, p.start as usize, p.toks, &raw);
                        y.data[r * hid..(r + p.toks.len()) * hid].copy_from_slice(&yp.data);
                        r += p.toks.len();
                    }
                    ai += 1;
                    y
                }
                _ => return Err(ExecutorError(format!("layer {l}: weights of another kind"))),
            };
            combine(&mut h, &y, &m.beta);
            let m = mix(&lw.mlp_mixer, &h, hid, eps);
            let (y, _) = moe(&c.moe, &lw.moe, &m.x);
            combine(&mut h, &y, &m.beta);
        }
        let mut r = 0;
        Ok(inputs
            .into_iter()
            .map(|kept| {
                let rows: Vec<usize> = (r..r + kept.len()).collect();
                r += kept.len();
                (h.select_rows(&rows), kept)
            })
            .collect())
    }

    /// The head's logits at rows of the four streams: the final mixer, then the head.
    fn logits_of(&self, streams: &Matrix) -> Matrix {
        self.model.head(&self.model.final_mix(streams))
    }

    /// The drafter's layer over rows at its entries `start..` (its state `st` holding
    /// exactly the entries before): row `r` combines the embedding of `toks[r]` with the
    /// four streams `hidden.row(r)`. The model's MTP forward, step by step, so the
    /// indexer's raw keys are at hand. Returns its logits at `logits` (offsets), its
    /// output streams and the rows' indexer projections.
    fn drafter_pass(
        &self,
        st: &mut AttentionState,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<(Matrix, Matrix, Matrix), ExecutorError> {
        let model = &self.model;
        let c = model.config();
        let (hid, eps, streams) = (c.hidden_size, c.rms_norm_eps, c.streams);
        let w = &model.weights.mtp[0];
        let BlockWeights::Attention(aw) = &w.layer.block else {
            return Err(ExecutorError("the MTP layer is no attention layer".into()));
        };
        let e = model.embed(toks).map_err(err)?;
        let mut en = Matrix::zeros(e.rows, hid);
        let mut hn = Matrix::zeros(e.rows * streams, hid);
        for r in 0..e.rows {
            en.row_mut(r)
                .copy_from_slice(&zrms(e.row(r), &w.pre_fc_norm_embedding, eps));
            let n = zrms(hidden.row(r), &w.pre_fc_norm_hidden, eps);
            hn.data[r * c.stream_width()..(r + 1) * c.stream_width()].copy_from_slice(&n);
        }
        let e1 = linear_bf16_rows(&en, &w.fc_embedding);
        let h1 = linear_bf16_rows(&hn, &w.fc_hidden);
        let mut h = Matrix::zeros(e.rows, c.stream_width());
        for r in 0..e.rows {
            let er = e1.row(r);
            for (s, hs) in h.row_mut(r).chunks_exact_mut(hid).enumerate() {
                for ((o, &x), &y) in hs.iter_mut().zip(h1.row(r * streams + s)).zip(er) {
                    *o = bf16_round(x + y);
                }
            }
        }
        let m = mix(&w.layer.attn_mixer, &h, hid, eps);
        let (y, _, raw) = attention_mix_with_index(&self.geometry(), aw, st, &m.x, start);
        combine(&mut h, &y, &m.beta);
        let m = mix(&w.layer.mlp_mixer, &h, hid, eps);
        let (y, _) = moe(&c.moe, &w.layer.moe, &m.x);
        combine(&mut h, &y, &m.beta);
        let mixed = mix(&w.final_mixer, &h, hid, eps).x;
        let logits = model.head(&mixed.select_rows(logits));
        Ok((logits, h, raw))
    }

    /// The drafter's rows at positions `from..from + toks.len()` (`from >= 1`), written
    /// to the pages: row `s` consumes the token at `s` and `hidden` row `s - from` (the
    /// target's streams at `s - 1`). Returns its logits at `logits` and its streams.
    fn drafter_rows(
        &mut self,
        slot: Slot,
        from: u32,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<(Matrix, Matrix), ExecutorError> {
        assert!(from >= 1, "no drafter row at position 0");
        let mut st = self.gather(slot, DRAFTER, 0, 1, from - 1);
        let (l, streams, raw) =
            self.drafter_pass(&mut st, (from - 1) as usize, toks, hidden, logits)?;
        self.scatter(slot, DRAFTER, 0, 1, &st, (from - 1) as usize, toks, &raw);
        Ok((l, streams))
    }

    /// The target's streams at `pos` for `slot`: from what its last row left, or from
    /// the boundary tap of the drafter block ending there (after a resume).
    fn hidden_before(&self, slot: Slot, pos: u32) -> Vec<f32> {
        if let Some(h) = self.hiddens[slot as usize].get(pos) {
            return h;
        }
        let b = self.block_of(slot, DRAFTER, pos);
        self.pools[DRAFTER]
            .read_tap(b, pos)
            .unwrap_or_else(|| panic!("slot {slot}: no drafter state at {pos}"))
            .to_vec()
    }

    /// A row's checks and its fold: the state at its `context_len`.
    fn prepare(&mut self, row: Row) -> Prepared {
        let slot = row.slot;
        let bs = self.cfg.block_size;
        let StateRow { base, base_len } = row.base;
        match self.tails[slot as usize].base {
            Some(b) => assert_eq!(
                b,
                (base, base_len),
                "slot {slot}: the row names base {base}@{base_len}, the slot's is {}@{}",
                b.0,
                b.1
            ),
            None => {
                assert_eq!(
                    row.c, base_len,
                    "slot {slot}: a fresh slot starts at its base"
                );
                self.tails[slot as usize].set((base, base_len), 0, |_, _| {});
            }
        }
        assert!(
            base_len.is_multiple_of(bs) && base_len <= row.c,
            "slot {slot}: a base at {base_len} is no boundary at most {}",
            row.c
        );
        let e_end = row.p + 1;
        let write_lens: Vec<u32> = row.writes.iter().map(|w| w.len).collect();
        for (i, w) in row.writes.iter().enumerate() {
            assert!(
                w.len > base_len && w.len <= e_end && w.len.is_multiple_of(bs),
                "slot {slot}: a state write at {} outside ({base_len}, {e_end}]",
                w.len
            );
            assert!(
                i == 0 || row.writes[i - 1].len < w.len,
                "state writes out of order"
            );
            assert!(
                w.buffer != NULL_STATE && (w.buffer as usize) < self.cfg.state_buffers as usize,
                "a state write into buffer {}",
                w.buffer
            );
            if w.buffer == base {
                assert_eq!(
                    i + 1,
                    row.writes.len(),
                    "slot {slot}: its base overwritten early"
                );
            } else {
                assert!(
                    self.states.is_zero(w.buffer),
                    "state buffer {}: written while it holds a state",
                    w.buffer
                );
            }
        }
        // The state at `c`: the slot's live state (where its last row's host tokens
        // ended) or else its base, folded over the tail to `c`, storing the boundaries
        // the fold passes.
        let mut snaps: BTreeMap<u32, Qwen4State> = BTreeMap::new();
        let kept: Vec<TailEntry> = (base_len..row.c)
            .map(|pos| {
                self.layout
                    .unpack_entry(self.tails[slot as usize].entry(pos))
            })
            .collect();
        let live = self
            .live
            .holds(slot)
            .filter(|&l| l >= base_len && l <= row.c && write_lens.iter().all(|&w| w > l));
        let (mut state, from) = match live {
            Some(l) => (self.layout.unpack(self.live.read(slot, l)), l),
            None => (self.load_base(base, base_len), base_len),
        };
        for (i, entry) in kept.iter().enumerate().skip((from - base_len) as usize) {
            self.advance(&mut state, entry);
            let len = base_len + i as u32 + 1;
            if write_lens.contains(&len) {
                snaps.insert(len, state.clone());
            }
        }
        Prepared {
            row,
            write_lens,
            kept,
            state,
            snaps,
        }
    }

    /// The host rows whose target logits a row needs: its last for sampling, every one
    /// when recording.
    fn host_logit_rows(&self, row: &Row) -> Vec<usize> {
        if self.cfg.record {
            (0..row.toks.len()).collect()
        } else if row.sample {
            vec![row.toks.len() - 1]
        } else {
            Vec::new()
        }
    }

    /// A row after the target's pass over its host tokens, which left `state` at its last
    /// host position, its streams `streams_a`, its recurrence inputs `inputs_a` and the
    /// head's logits `logits_a` at [`Self::host_logit_rows`]: the states it stores, the
    /// drafter, the drafts' verification, acceptance, and what the slot keeps.
    fn finish(
        &mut self,
        prep: Prepared,
        streams_a: Matrix,
        inputs_a: Vec<TailEntry>,
        logits_a: Matrix,
    ) -> Result<Row, ExecutorError> {
        let Prepared {
            mut row,
            kept,
            mut state,
            mut snaps,
            ..
        } = prep;
        let slot = row.slot;
        let bs = self.cfg.block_size;
        let StateRow { base, base_len } = row.base;
        let e_end = row.p + 1;
        let toks = row.toks.clone();
        {
            let layout = &self.layout;
            self.live.write(slot, e_end, |d| layout.pack(&state, d));
        }
        for w in &row.writes {
            let s = snaps
                .remove(&w.len)
                .unwrap_or_else(|| panic!("slot {slot}: no state at {}", w.len));
            self.store(slot, w.buffer, w.len, &s);
        }
        let host_logit_rows = self.host_logit_rows(&row);
        for (i, &r) in host_logit_rows.iter().enumerate() {
            row.target_logits
                .insert(row.c + r as u32, logits_a.row(i).to_vec());
        }
        let (c0, p0) = (row.c, row.p);
        let stream_row = move |pos: u32, a: &Matrix, b: &Matrix| -> Vec<f32> {
            if pos <= p0 {
                a.row((pos - c0) as usize).to_vec()
            } else {
                b.row((pos - e_end) as usize).to_vec()
            }
        };

        // The drafter's rows over the host positions.
        let drafting = self.pools.len() > DRAFTER;
        let mut draft_streams = None;
        if drafting {
            let from = row.c.max(1);
            if from <= row.p {
                let mut hidden = Matrix::zeros((e_end - from) as usize, streams_a.cols);
                for (i, s) in (from..e_end).enumerate() {
                    let h = if s == row.c {
                        self.hidden_before(slot, s - 1)
                    } else {
                        streams_a.row((s - 1 - row.c) as usize).to_vec()
                    };
                    hidden.row_mut(i).copy_from_slice(&h);
                }
                let n = (e_end - from) as usize;
                let wanted: Vec<usize> = if self.cfg.record {
                    (0..n).collect()
                } else if row.k > 0 {
                    vec![n - 1]
                } else {
                    Vec::new()
                };
                let dtoks = toks[(from - row.c) as usize..].to_vec();
                let (dl, ds) = self.drafter_rows(slot, from, &dtoks, &hidden, &wanted)?;
                for (i, &r) in wanted.iter().enumerate() {
                    row.drafter_logits
                        .push((from + r as u32, dl.row(i).to_vec()));
                }
                if row.k > 0 {
                    let last = wanted
                        .iter()
                        .position(|&r| r == n - 1)
                        .expect("the last row");
                    row.chain_logits.push(dl.row(last).to_vec());
                    draft_streams = Some(ds.select_rows(&[n - 1]));
                }
            }
        }

        // The draft chain: the row at `p` drafts the first token; the layer then recurses
        // on its own output streams, in a copy of its state.
        if row.k > 0 {
            let mut st = self.gather(slot, DRAFTER, 0, 1, row.p);
            let mut prev = draft_streams.expect("the row at p");
            for i in 0..row.k as usize {
                let logits = row.chain_logits[i].clone();
                self.draw(&mut row, &logits);
                if i + 1 == row.k as usize {
                    break;
                }
                let d = row.drafts[i];
                let (l, s, _) =
                    self.drafter_pass(&mut st, row.p as usize + i, &[d], &prev, &[0])?;
                row.chain_logits.push(l.row(0).to_vec());
                prev = s;
            }
        }

        // The target over the drafts, from the state the host tokens left; nothing it
        // computes is stored but its KV in the reserved positions.
        let drafts = row.drafts.clone();
        let (streams_b, inputs_b) = if drafts.is_empty() {
            (Matrix::zeros(0, streams_a.cols), Vec::new())
        } else {
            let mut context = row.context.clone();
            for &t in &toks {
                advance_context(&mut context, t);
            }
            let mut none = BTreeMap::new();
            let pass = Pass {
                slot,
                start: e_end,
                toks: &drafts,
                context,
                state: &mut state,
                writes: &[],
                snaps: &mut none,
            };
            self.target(&mut [pass])?
                .pop()
                .expect("one pass, one result")
        };
        if !drafts.is_empty() {
            let logits_b = self.logits_of(&streams_b);
            for i in 0..drafts.len() {
                row.target_logits
                    .insert(e_end + i as u32, logits_b.row(i).to_vec());
            }
        }

        // Sampling and chain acceptance.
        if row.sample {
            let params = row.params;
            row.produced = if row.k == 0 {
                vec![sampling::sample(
                    self.spec.logits(&row.target_logits[&row.p]),
                    &params,
                    row.p as u64 + 1,
                )]
            } else {
                let p_rows: Vec<Vec<f64>> = (row.p..=row.p + row.k)
                    .map(|pos| {
                        sampling::processed_probs(
                            self.spec.logits(&row.target_logits[&pos]),
                            &params,
                        )
                    })
                    .collect();
                sampling::chain_accept(&p_rows, &row.drafts, &params, row.p as u64 + 1)
            };
        }
        let accepted = row.produced.len().saturating_sub(1) as u32;

        // The drafter's rows at the accepted drafts, rewritten from the target's streams:
        // the chain ran them from its own outputs, and a sealed block must hold the
        // canonical rows.
        if drafting && accepted > 0 {
            let mut hidden = Matrix::zeros(accepted as usize, streams_a.cols);
            for i in 0..accepted {
                let h = stream_row(row.p + i, &streams_a, &streams_b);
                hidden.row_mut(i as usize).copy_from_slice(&h);
            }
            let wanted: Vec<usize> = if self.cfg.record {
                (0..accepted as usize).collect()
            } else {
                Vec::new()
            };
            let dtoks = drafts[..accepted as usize].to_vec();
            let (dl, _) = self.drafter_rows(slot, e_end, &dtoks, &hidden, &wanted)?;
            for (i, &r) in wanted.iter().enumerate() {
                row.drafter_logits
                    .push((e_end + r as u32, dl.row(i).to_vec()));
            }
        }

        // Drafter state and boundary taps: the target's streams at the positions the next
        // row may continue from, and at every block's last position computed.
        if drafting {
            let last = row.p + accepted;
            for q in row.c..=last {
                if (q + 1).is_multiple_of(bs) {
                    let b = self.writable_block(slot, DRAFTER, q);
                    let h = stream_row(q, &streams_a, &streams_b);
                    self.pools[DRAFTER].write_tap(b, q, &h);
                }
            }
            let keep: Vec<(u32, Vec<f32>)> = (row.p..=row.p + row.k)
                .map(|pos| (pos, stream_row(pos, &streams_a, &streams_b)))
                .collect();
            self.hiddens[slot as usize].set(&keep);
        }

        // The tail: every position past the new base, drafts included.
        let (new_base, new_len) = row
            .writes
            .last()
            .map_or((base, base_len), |w| (w.buffer, w.len));
        let mut all: Vec<TailEntry> = kept;
        all.extend(inputs_a);
        all.extend(inputs_b);
        let tail: Vec<TailEntry> = all.split_off((new_len - base_len) as usize);
        let layout = &self.layout;
        self.tails[slot as usize].set((new_base, new_len), tail.len(), |i, d| {
            layout.pack_entry(&tail[i], d)
        });
        Ok(row)
    }

    /// Takes the next draft: the first is the shared-draw proposal (`sampling::propose`)
    /// for the position it drafts, from the drafter's logits with the request's
    /// parameters; the deeper ones are the drafter's argmax.
    fn draw(&self, row: &mut Row, logits: &[f32]) {
        let logits = Logits::new(logits, self.spec.sampleable_vocab_size);
        let d = if row.drafts.is_empty() {
            sampling::propose(logits, &row.params, u64::from(row.p) + 1)
        } else {
            sampling::argmax(logits)
        };
        row.drafts.push(d);
    }

    fn maintain(&mut self, step: &StepInput) {
        let state = self.state_pool();
        for m in &step.maintenance {
            match *m {
                Maintenance::SaveState { slot, len, buffer } => {
                    let tail = &self.tails[slot as usize];
                    let (base, _) = tail
                        .base
                        .expect("a state saved from a slot that holds none");
                    assert!(
                        len.is_multiple_of(self.cfg.block_size),
                        "a state saved off a boundary"
                    );
                    assert!(
                        buffer == base || self.states.is_zero(buffer),
                        "state buffer {buffer}: saved into while it holds a state"
                    );
                    let s = self.fold(slot, len);
                    self.store(slot, buffer, len, &s);
                }
                Maintenance::ResetSlot { slot } => self.reset_slot(slot),
                Maintenance::Copy { group, src, dst } => {
                    assert_ne!(group, state, "a copy names the state pool");
                    self.pools[group as usize].copy(src, dst);
                }
                Maintenance::Zero { group, block } => {
                    if group == state {
                        self.states.zero(block);
                    } else {
                        self.pools[group as usize].zero(block);
                    }
                    if self.cfg.record {
                        self.zero_log.push((self.steps, group, block));
                    }
                }
                Maintenance::Encrypt {
                    group,
                    block,
                    key,
                    nonce,
                }
                | Maintenance::Decrypt {
                    group,
                    block,
                    key,
                    nonce,
                } => {
                    let encrypt = matches!(m, Maintenance::Encrypt { .. });
                    let key = step
                        .kv_keys
                        .get(key as usize)
                        .unwrap_or_else(|| panic!("maintenance names key {key}, not in the step"));
                    if group == state {
                        self.states.crypt(block, key, &nonce, encrypt);
                    } else {
                        self.pools[group as usize].crypt(block, key, &nonce, encrypt);
                    }
                    if self.cfg.record {
                        self.crypt_log.push((self.steps, group, block, encrypt));
                    }
                }
                Maintenance::Demote { group, block, host } => {
                    if group == state {
                        assert!(
                            self.states.is_encrypted(block),
                            "state buffer {block}: demote of a plaintext buffer"
                        );
                        let to = self.host_states.as_mut().expect("a host tier");
                        StatePool::transfer(&self.states, block, to, host);
                    } else {
                        let g = group as usize;
                        assert!(
                            self.pools[g].is_encrypted(block),
                            "group {group} block {block}: demote of a plaintext block"
                        );
                        Pool::transfer(&self.pools[g], block, &mut self.host_pools[g], host);
                    }
                    if self.cfg.record {
                        self.transfer_log
                            .push((self.steps, group, block, host, true));
                    }
                }
                Maintenance::Promote { group, host, block } => {
                    if group == state {
                        let from = self.host_states.as_ref().expect("a host tier");
                        assert!(
                            from.is_encrypted(host),
                            "state host buffer {host}: promote of a buffer holding no ciphertext"
                        );
                        assert!(
                            self.states.is_zero(block),
                            "state buffer {block}: promote into a buffer that is not zero"
                        );
                        StatePool::transfer(from, host, &mut self.states, block);
                    } else {
                        let g = group as usize;
                        assert!(
                            self.host_pools[g].is_encrypted(host),
                            "group {group} host block {host}: promote of a block holding no ciphertext"
                        );
                        assert!(
                            self.pools[g].block_is_zero(block)
                                && !self.pools[g].is_encrypted(block),
                            "group {group} block {block}: promote into a block that is not zero"
                        );
                        Pool::transfer(&self.host_pools[g], host, &mut self.pools[g], block);
                    }
                    if self.cfg.record {
                        self.transfer_log
                            .push((self.steps, group, block, host, false));
                    }
                }
                Maintenance::ZeroHost { group, host } => {
                    if group == state {
                        self.host_states.as_mut().expect("a host tier").zero(host);
                    } else {
                        self.host_pools[group as usize].zero(host);
                    }
                    if self.cfg.record {
                        self.host_zero_log.push((self.steps, group, host));
                    }
                }
            }
        }
    }

    fn row_of(&self, step: &StepInput, i: usize, e: &SeqEntry, writes: Vec<StateWrite>) -> Row {
        assert!(e.num_tokens >= 1, "a row needs at least one host token");
        let start = e.token_start as usize;
        let end = start + e.num_tokens as usize;
        for (j, &pos) in step.positions[start..end].iter().enumerate() {
            assert_eq!(
                pos,
                e.context_len + j as u32,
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
        let history = &step.aux.history_ids[i * h..(i + 1) * h];
        let reset = self.model.config().ngram.reset_token;
        let context = history
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                if (e.context_len as usize + j) < h {
                    reset
                } else {
                    t
                }
            })
            .collect();
        Row {
            slot: e.slot,
            c: e.context_len,
            p,
            k,
            sample: e.sample,
            params: e.sampling,
            toks: step.token_ids[start..end].to_vec(),
            context,
            base: step.aux.state_rows[i],
            writes,
            drafts: Vec::new(),
            produced: Vec::new(),
            target_logits: BTreeMap::new(),
            drafter_logits: Vec::new(),
            chain_logits: Vec::new(),
        }
    }
}

fn err(e: eidola_engine_model::Error) -> ExecutorError {
    ExecutorError(e.to_string())
}

fn refuse_lock(e: std::io::Error) -> ! {
    panic!(
        "cannot lock the host tier into memory ({e}); raise the memory-lock limit \
         (RLIMIT_MEMLOCK) or give the executor no host tier"
    )
}

impl Executor for Qwen4CpuExecutor {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        if step.seqs.len() as u32 > step.bucket.max_seqs
            || step.query_tokens() > step.bucket.max_tokens
        {
            return Err(ExecutorError("batch exceeds its bucket".into()));
        }
        self.maintain(step);
        for u in &step.table_updates {
            self.set_table(u.slot, u.group, u.index, u.block);
        }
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
        let mut by_row: HashMap<u32, Vec<StateWrite>> = HashMap::new();
        let mut written = std::collections::HashSet::new();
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
            rows.push(self.row_of(step, i, e, by_row.remove(&(i as u32)).unwrap_or_default()));
        }
        // Every row's fold, then the target's pass over every row's host tokens at once,
        // and the head over the rows that need logits, then the rest of each row in turn.
        let mut preps: Vec<Prepared> = rows.into_iter().map(|row| self.prepare(row)).collect();
        let passes = {
            let mut passes: Vec<Pass<'_>> = preps
                .iter_mut()
                .map(|p| Pass {
                    slot: p.row.slot,
                    start: p.row.c,
                    toks: &p.row.toks,
                    context: p.row.context.clone(),
                    state: &mut p.state,
                    writes: &p.write_lens,
                    snaps: &mut p.snaps,
                })
                .collect();
            self.target(&mut passes)?
        };
        let wanted: Vec<Vec<usize>> = preps.iter().map(|p| self.host_logit_rows(&p.row)).collect();
        let mut picked = Vec::new();
        for ((streams, _), rows) in passes.iter().zip(&wanted) {
            picked.extend(rows.iter().map(|&r| streams.row(r).to_vec()));
        }
        let width = self.model.config().stream_width();
        let logits = self.logits_of(&Matrix::from_vec(picked.len(), width, picked.concat()));
        let mut done = Vec::with_capacity(preps.len());
        let mut at = 0;
        for ((prep, (streams_a, inputs_a)), rows) in preps.into_iter().zip(passes).zip(&wanted) {
            let mine: Vec<usize> = (at..at + rows.len()).collect();
            at += rows.len();
            done.push(self.finish(prep, streams_a, inputs_a, logits.select_rows(&mine))?);
        }

        let stride = self.spec.max_draft_tokens + 1;
        let mut out = StepOutput {
            tokens: vec![0; done.len() * stride as usize],
            stride,
            num_tokens: vec![0; done.len()],
            logits: step.return_logits.then(Vec::new),
        };
        for (i, row) in done.iter().enumerate() {
            let base = i * stride as usize;
            out.tokens[base..base + row.produced.len()].copy_from_slice(&row.produced);
            out.num_tokens[i] = row.produced.len() as u32;
            if let Some(l) = out.logits.as_mut() {
                l.push(
                    (0..row.produced.len() as u32)
                        .map(|j| row.target_logits[&(row.p + j)].clone())
                        .collect(),
                );
            }
        }
        if self.cfg.record {
            for row in done {
                let mut tokens = self.prefix_tokens(row.slot, row.c);
                tokens.extend(&row.toks);
                tokens.extend(&row.drafts);
                self.records
                    .lock()
                    .expect("records lock")
                    .push(Qwen4RowRecord {
                        slot: row.slot,
                        context_len: row.c,
                        num_tokens: row.p + 1 - row.c,
                        tokens,
                        target_logits: row.target_logits.into_iter().collect(),
                        drafter_logits: row.drafter_logits,
                        chain_logits: row.chain_logits,
                        drafts: row.drafts,
                        produced: row.produced,
                        sampling: row.params,
                    });
            }
        }
        Ok(out)
    }
}
