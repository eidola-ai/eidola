//! [`RecurrentExecutor`]: the serving core's [`Executor`] over the model crate's reference
//! numerics. It decides what runs where, and keeps what the seam says it keeps; every
//! computation is the model's ([`RecurrentModel`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use eidola_engine::executor::{
    Executor, ExecutorError, Maintenance, SeqEntry, Slot, StateRow, StateWrite, StepInput,
    StepOutput,
};
use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine::spec::{
    AttentionKind, Coverage, KvGroupSpec, KvRole, ModelSpec, NULL_STATE, StateGroupSpec, StateSpec,
};
use eidola_engine_model::Matrix;
use eidola_engine_model::deltanet::token_state;

use super::state::{Inputs, Layout, State};
use super::{
    DRAFTER, Kv, Pass, RecurrentExecutorConfig, RecurrentModel, RowRecord, Shape, StoredState,
};
use crate::page::PageBuf;
use crate::pool::{GroupLayout, Pool};
use crate::state::{SlotTail, StatePool};

/// Per-slot model state: the target's rows at the positions the slot's last row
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

/// The CPU executor for a model with a recurrent state.
pub struct RecurrentExecutor<M: RecurrentModel> {
    model: Arc<M>,
    cfg: RecurrentExecutorConfig,
    spec: ModelSpec,
    layout: Layout,
    shape: Shape,
    kv: Kv,
    host_pools: Vec<Pool>,
    states: StatePool,
    host_states: Option<StatePool>,
    tails: Vec<SlotTail>,
    /// Per slot (buffer `slot`), the state where its last row's host tokens ended.
    live: StatePool,
    hiddens: Vec<Hiddens>,
    steps: u64,
    zero_log: Vec<(u64, u32, u32)>,
    crypt_log: Vec<(u64, u32, u32, bool)>,
    transfer_log: Vec<(u64, u32, u32, u32, bool)>,
    host_zero_log: Vec<(u64, u32, u32)>,
    records: Mutex<Vec<RowRecord>>,
    stored: Mutex<Vec<StoredState>>,
}

impl<M: RecurrentModel> std::fmt::Debug for RecurrentExecutor<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecurrentExecutor")
            .field("cfg", &self.cfg)
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

/// A row between its fold and the target's pass.
struct Prepared {
    row: Row,
    write_lens: Vec<u32>,
    kept: Vec<Inputs>,
    state: State,
    snaps: BTreeMap<u32, State>,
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
    /// The token ids before `c` the model reads (`ModelSpec::token_history` of them).
    history: Vec<u32>,
    base: StateRow,
    writes: Vec<StateWrite>,
    drafts: Vec<u32>,
    produced: Vec<u32>,
    target_logits: BTreeMap<u32, Vec<f32>>,
    drafter_logits: Vec<(u32, Vec<f32>)>,
    chain_logits: Vec<Vec<f32>>,
}

impl<M: RecurrentModel> RecurrentExecutor<M> {
    /// An executor over `model`. Panics on a configuration the model cannot run.
    pub fn new(model: Arc<M>, cfg: RecurrentExecutorConfig) -> Self {
        let shape = model.shape();
        assert!(
            !shape.deltanet_layers.is_empty() && shape.attention_layers > 0,
            "the executor runs a model with both layer kinds: its recurrent state is the \
             DeltaNet layers' and its tokens are read back from the attention layers' row tags"
        );
        assert!(
            shape.ngram.is_none_or(|n| n.conv_history > 0),
            "an n-gram injection keeps a convolution history"
        );
        assert!(
            cfg.block_size.is_multiple_of(shape.block_multiple),
            "the block size {} is a multiple of {}, the model's attention index group",
            cfg.block_size,
            shape.block_multiple
        );
        let k = cfg.draft_tokens;
        // Every draft depth runs MTP layer 0: a model of more layers would draft
        // without the rest.
        let mtp_layers = shape.mtp_layers;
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
            num_kv_heads: shape.num_kv_heads,
            head_dim_qk: shape.head_dim,
            head_dim_v: shape.head_dim,
            tap_width: tap,
            index_width: shape.index_width,
        };
        let mut layouts = vec![layout(shape.attention_layers, 0)];
        if k > 0 {
            layouts.push(layout(1, shape.hidden_width));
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
        let state_layout = Layout::new(&shape);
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
            num_kv_heads: shape.num_kv_heads as u32,
            head_dim_qk: shape.head_dim as u32,
            head_dim_v: shape.head_dim as u32,
            num_blocks: cfg.num_blocks,
            host_blocks: cfg.host_blocks,
            ratio: 1,
            device: 0,
            coverage: Coverage::All,
        };
        let mut kv_groups = vec![kv_group(
            "attention",
            KvRole::Target,
            shape.attention_layers,
        )];
        if k > 0 {
            kv_groups.push(kv_group("mtp", KvRole::Drafter, 1));
        }
        let mut state_groups = vec![StateGroupSpec {
            name: "deltanet".into(),
            num_layers: shape.deltanet_layers.len() as u32,
            device: 0,
            image_bytes: (state_layout.deltanet_floats() * 4 + 4) as u64,
        }];
        if let Some(n) = shape.ngram {
            state_groups.push(StateGroupSpec {
                name: "ngram".into(),
                num_layers: n.injections as u32,
                device: 0,
                image_bytes: (state_layout.ngram_floats() * 4) as u64,
            });
        }
        let tail_positions = cfg.block_size - 1 + k;
        let spec = ModelSpec {
            vocab_size: shape.vocab_size as u32,
            sampleable_vocab_size: cfg.sampleable_vocab_size,
            block_size: cfg.block_size,
            max_model_len: cfg.max_model_len,
            kv_groups,
            max_draft_tokens: k,
            num_state_slots: cfg.num_state_slots,
            buckets: cfg.buckets.clone(),
            window_chain: None,
            token_history: shape.ngram.map_or(0, |n| n.context),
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
            kv: Kv::new(cfg.block_size, pools, slots, width),
            tails: (0..slots)
                .map(|_| SlotTail::new(tail_floats, tail_positions as usize))
                .collect(),
            live: StatePool::new(floats, slots),
            hiddens: (0..slots)
                .map(|_| Hiddens::new(k as usize + 1, shape.hidden_width))
                .collect(),
            layout: state_layout,
            model,
            cfg,
            spec,
            shape,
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

    pub fn model(&self) -> &Arc<M> {
        &self.model
    }

    pub fn config(&self) -> &RecurrentExecutorConfig {
        &self.cfg
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The pool index maintenance names the state pool by.
    fn state_pool(&self) -> u32 {
        self.kv.pools.len() as u32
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
        self.kv.pools[group as usize].block_is_zero(block)
    }

    pub fn block_is_encrypted(&self, group: u32, block: u32) -> bool {
        if group == self.state_pool() {
            return self.states.is_encrypted(block);
        }
        self.kv.pools[group as usize].is_encrypted(block)
    }

    /// A block's (or state buffer's) image as words, in its cipher's order.
    pub fn block_image(&self, group: u32, block: u32) -> Vec<u32> {
        if group == self.state_pool() {
            return self.states.image(block);
        }
        self.kv.pools[group as usize].image(block)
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
        self.kv.is_unmapped(slot)
            && self.tails[s].is_zero()
            && self.live.is_zero(slot)
            && self.hiddens[s].is_zero()
    }

    /// Rows recorded since the last call.
    pub fn take_records(&self) -> Vec<RowRecord> {
        std::mem::take(&mut *self.records.lock().expect("records lock"))
    }

    /// States stored since the last call.
    pub fn take_stored(&self) -> Vec<StoredState> {
        std::mem::take(&mut *self.stored.lock().expect("stored lock"))
    }

    /// Bytes one KV block of `group` takes, and one state buffer.
    pub fn block_bytes(&self, group: u32) -> usize {
        if group == self.state_pool() {
            return self.states.buffer_bytes();
        }
        self.kv.pools[group as usize].block_bytes()
    }

    /// The floats of a state buffer that hold the n-gram injections' part (tests): their
    /// offset and length in the image.
    pub fn ngram_part(&self) -> std::ops::Range<usize> {
        let at = self.layout.deltanet_floats();
        at..at + self.layout.ngram_floats()
    }

    fn reset_slot(&mut self, slot: Slot) {
        let s = slot as usize;
        self.kv.unmap(slot);
        self.tails[s].reset();
        self.live.zero(slot);
        self.hiddens[s].reset();
    }

    /// The state at `len` for `slot`: its base, folded over its tail.
    fn fold(&self, slot: Slot, len: u32) -> State {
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

    fn load_base(&self, base: u32, base_len: u32) -> State {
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
    fn advance(&self, state: &mut State, entry: &Inputs) {
        let layers = state.deltanet.iter_mut().zip(&entry.deltanet);
        for ((s, (mixed, a, b)), &l) in layers.zip(&self.shape.deltanet_layers) {
            token_state(&self.shape.deltanet, s, mixed, a, b, &self.model.core(l));
        }
        for (h, n) in state.ngram.iter_mut().zip(&entry.ngram) {
            self.layout.push_ngram(h, n);
        }
    }

    /// Stores the state at `len` into `buffer`.
    fn store(&mut self, slot: Slot, buffer: u32, len: u32, state: &State) {
        let layout = &self.layout;
        self.states.write(buffer, len, |d| layout.pack(state, d));
        if self.cfg.record {
            let tokens = self.kv.tokens(slot, len);
            self.stored.lock().expect("stored lock").push(StoredState {
                slot,
                len,
                tokens,
                state: state.clone(),
            });
        }
    }

    /// The target's row at `pos` for `slot`: from what its last row left, or from the
    /// boundary tap of the drafter block ending there (after a resume).
    fn hidden_before(&self, slot: Slot, pos: u32) -> Vec<f32> {
        if let Some(h) = self.hiddens[slot as usize].get(pos) {
            return h;
        }
        (self.kv.tap(slot, pos))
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
        let mut snaps: BTreeMap<u32, State> = BTreeMap::new();
        let kept: Vec<Inputs> = (base_len..row.c)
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
    /// host position, its rows `hidden_a`, its recurrence inputs `inputs_a` and the
    /// head's logits `logits_a` at [`Self::host_logit_rows`]: the states it stores, the
    /// drafter, the drafts' verification, acceptance, and what the slot keeps.
    fn finish(
        &mut self,
        prep: Prepared,
        hidden_a: Matrix,
        inputs_a: Vec<Inputs>,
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
        let hidden_row = move |pos: u32, a: &Matrix, b: &Matrix| -> Vec<f32> {
            if pos <= p0 {
                a.row((pos - c0) as usize).to_vec()
            } else {
                b.row((pos - e_end) as usize).to_vec()
            }
        };

        // The drafter's rows over the host positions.
        let drafting = self.kv.pools.len() > DRAFTER;
        let mut draft_hidden = None;
        if drafting {
            let from = row.c.max(1);
            if from <= row.p {
                let mut hidden = Matrix::zeros((e_end - from) as usize, hidden_a.cols);
                for (i, s) in (from..e_end).enumerate() {
                    let h = if s == row.c {
                        self.hidden_before(slot, s - 1)
                    } else {
                        hidden_a.row((s - 1 - row.c) as usize).to_vec()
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
                let out =
                    (self.model).draft_rows(&mut self.kv, slot, from, &dtoks, &hidden, &wanted)?;
                for (i, &r) in wanted.iter().enumerate() {
                    row.drafter_logits
                        .push((from + r as u32, out.logits.row(i).to_vec()));
                }
                if row.k > 0 {
                    let last = wanted
                        .iter()
                        .position(|&r| r == n - 1)
                        .expect("the last row");
                    row.chain_logits.push(out.logits.row(last).to_vec());
                    draft_hidden = Some(out.hidden.select_rows(&[n - 1]));
                }
            }
        }

        // The draft chain: the row at `p` drafts the first token; the layer then recurses
        // on its own output, in a copy of its KV.
        if row.k > 0 {
            let mut st = self.model.drafter_kv(&self.kv, slot, row.p);
            let mut prev = draft_hidden.expect("the row at p");
            for i in 0..row.k as usize {
                let logits = Logits::new(&row.chain_logits[i], self.spec.sampleable_vocab_size);
                let d = self
                    .model
                    .draw(i, logits, &row.params, row.p + 1 + i as u32);
                row.drafts.push(d);
                if i + 1 == row.k as usize {
                    break;
                }
                let out = (self.model).draft(&mut st, row.p as usize + i, &[d], &prev, &[0])?;
                row.chain_logits.push(out.logits.row(0).to_vec());
                prev = out.hidden;
            }
        }

        // The target over the drafts, from the state the host tokens left; nothing it
        // computes is stored but its KV in the reserved positions.
        let drafts = row.drafts.clone();
        let (hidden_b, inputs_b) = if drafts.is_empty() {
            (Matrix::zeros(0, hidden_a.cols), Vec::new())
        } else {
            let ids = [&row.history[..], &toks].concat();
            let history = &ids[ids.len() - row.history.len()..];
            let mut none = BTreeMap::new();
            let pass = Pass {
                slot,
                start: e_end,
                toks: &drafts,
                history,
                state: &mut state,
                writes: &[],
                snaps: &mut none,
            };
            self.model
                .target(&mut self.kv, &mut [pass])?
                .pop()
                .expect("one pass, one result")
        };
        if !drafts.is_empty() {
            let logits_b = self.model.logits(&hidden_b);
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

        // The drafter's rows at the accepted drafts, rewritten from the target's:
        // the chain ran them from its own outputs, and a sealed block must hold the
        // canonical rows.
        if drafting && accepted > 0 {
            let mut hidden = Matrix::zeros(accepted as usize, hidden_a.cols);
            for i in 0..accepted {
                let h = hidden_row(row.p + i, &hidden_a, &hidden_b);
                hidden.row_mut(i as usize).copy_from_slice(&h);
            }
            let wanted: Vec<usize> = if self.cfg.record {
                (0..accepted as usize).collect()
            } else {
                Vec::new()
            };
            let dtoks = drafts[..accepted as usize].to_vec();
            let out =
                (self.model).draft_rows(&mut self.kv, slot, e_end, &dtoks, &hidden, &wanted)?;
            for (i, &r) in wanted.iter().enumerate() {
                row.drafter_logits
                    .push((e_end + r as u32, out.logits.row(i).to_vec()));
            }
        }

        // Drafter state and boundary taps: the target's rows at the positions the next
        // row may continue from, and at every block's last position computed.
        if drafting {
            let last = row.p + accepted;
            for q in row.c..=last {
                if (q + 1).is_multiple_of(bs) {
                    let h = hidden_row(q, &hidden_a, &hidden_b);
                    self.kv.write_tap(slot, q, &h);
                }
            }
            let keep: Vec<(u32, Vec<f32>)> = (row.p..=row.p + row.k)
                .map(|pos| (pos, hidden_row(pos, &hidden_a, &hidden_b)))
                .collect();
            self.hiddens[slot as usize].set(&keep);
        }

        // The tail: every position past the new base, drafts included.
        let (new_base, new_len) = row
            .writes
            .last()
            .map_or((base, base_len), |w| (w.buffer, w.len));
        let mut all: Vec<Inputs> = kept;
        all.extend(inputs_a);
        all.extend(inputs_b);
        let tail: Vec<Inputs> = all.split_off((new_len - base_len) as usize);
        let layout = &self.layout;
        self.tails[slot as usize].set((new_base, new_len), tail.len(), |i, d| {
            layout.pack_entry(&tail[i], d)
        });
        Ok(row)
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
                    self.kv.pools[group as usize].copy(src, dst);
                }
                Maintenance::Zero { group, block } => {
                    if group == state {
                        self.states.zero(block);
                    } else {
                        self.kv.pools[group as usize].zero(block);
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
                        self.kv.pools[group as usize].crypt(block, key, &nonce, encrypt);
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
                            self.kv.pools[g].is_encrypted(block),
                            "group {group} block {block}: demote of a plaintext block"
                        );
                        Pool::transfer(&self.kv.pools[g], block, &mut self.host_pools[g], host);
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
                            self.kv.pools[g].block_is_zero(block)
                                && !self.kv.pools[g].is_encrypted(block),
                            "group {group} block {block}: promote into a block that is not zero"
                        );
                        Pool::transfer(&self.host_pools[g], host, &mut self.kv.pools[g], block);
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
        Row {
            slot: e.slot,
            c: e.context_len,
            p,
            k,
            sample: e.sample,
            params: e.sampling,
            toks: step.token_ids[start..end].to_vec(),
            history: step.aux.history_ids[i * h..(i + 1) * h].to_vec(),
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

fn refuse_lock(e: std::io::Error) -> ! {
    panic!(
        "cannot lock the host tier into memory ({e}); raise the memory-lock limit \
         (RLIMIT_MEMLOCK) or give the executor no host tier"
    )
}

impl<M: RecurrentModel> Executor for RecurrentExecutor<M> {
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
            self.kv.set_table(u.slot, u.group, u.index, u.block);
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
                    history: &p.row.history,
                    state: &mut p.state,
                    writes: &p.write_lens,
                    snaps: &mut p.snaps,
                })
                .collect();
            self.model.target(&mut self.kv, &mut passes)?
        };
        let wanted: Vec<Vec<usize>> = preps.iter().map(|p| self.host_logit_rows(&p.row)).collect();
        let mut picked = Vec::new();
        for ((hidden, _), rows) in passes.iter().zip(&wanted) {
            picked.extend(rows.iter().map(|&r| hidden.row(r).to_vec()));
        }
        let width = self.shape.hidden_width;
        let logits = self
            .model
            .logits(&Matrix::from_vec(picked.len(), width, picked.concat()));
        let mut done = Vec::with_capacity(preps.len());
        let mut at = 0;
        for ((prep, (hidden_a, inputs_a)), rows) in preps.into_iter().zip(passes).zip(&wanted) {
            let mine: Vec<usize> = (at..at + rows.len()).collect();
            at += rows.len();
            done.push(self.finish(prep, hidden_a, inputs_a, logits.select_rows(&mine))?);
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
                let mut tokens = self.kv.tokens(row.slot, row.c);
                tokens.extend(&row.toks);
                tokens.extend(&row.drafts);
                self.records.lock().expect("records lock").push(RowRecord {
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
