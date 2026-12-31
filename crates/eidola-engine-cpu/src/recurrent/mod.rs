//! The executor Qwen3.8 (and Qwen3.5) and Qwen4 share: full-attention KV paged per group
//! beside a recurrent state kept as buffers at block boundaries and a per-slot tail of
//! inputs, with MTP drafting. A model says what differs through [`RecurrentModel`]: its
//! passes over the paged KV, what its drafter reads, and how its first draft is drawn.
//!
//! * [`executor`] — [`RecurrentExecutor`], the [`eidola_engine::executor::Executor`].
//! * [`oracle`] — the dense oracle it is diffed against: the reference forward over a
//!   whole sequence, the drafter's rows, and the draft chain.
//! * `kv` — the pools and block tables the passes read and write.
//! * `state` — what a state buffer and a tail entry hold.

pub mod executor;
mod kv;
pub mod oracle;
mod state;

use std::collections::BTreeMap;

use eidola_engine::executor::{ExecutorError, Slot};
use eidola_engine::sampling::{Logits, SamplingParams};
use eidola_engine::spec::Bucket;
use eidola_engine_model::Matrix;
use eidola_engine_model::deltanet::{CoreWeights, DeltaNetSpec, token_core};

pub use executor::RecurrentExecutor;
pub use kv::Kv;
pub(crate) use kv::{DRAFTER, TARGET};
pub use state::{Inputs, State};

/// Executor configuration: memory geometry and drafting. The model fixes the rest.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentExecutorConfig {
    /// Positions per KV block, and the boundaries the recurrent state is stored at.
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
    /// Token ids the model may emit (the tokenizer's vocabulary); the head's rows past it
    /// take no part in sampling, drafting or acceptance.
    pub sampleable_vocab_size: u32,
    /// Testing aid: compute logits at every computed position, keep a
    /// [`RowRecord`] of every row and every stored state, and log every maintenance
    /// operation ([`RecurrentExecutor::zero_log`] and its siblings). Nothing drains the
    /// logs, so a serving executor leaves this off.
    pub record: bool,
}

/// Everything one row of one step computed, for checking against the dense oracle.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRecord {
    pub slot: Slot,
    /// Positions already in KV before the step.
    pub context_len: u32,
    pub num_tokens: u32,
    /// Tokens at positions `0 ..= p + k`: the prefix read back through the block tables,
    /// the host tokens, then the drafts.
    pub tokens: Vec<u32>,
    /// Target logits by position: every host position and every drafted one.
    pub target_logits: Vec<(u32, Vec<f32>)>,
    /// The drafter's canonical rows' logits by position (host positions, and accepted
    /// drafts' rows rewritten from the target's states).
    pub drafter_logits: Vec<(u32, Vec<f32>)>,
    /// The draft chain's logits, one row per draft: the logits each was drawn from.
    pub chain_logits: Vec<Vec<f32>>,
    pub drafts: Vec<u32>,
    pub produced: Vec<u32>,
    pub sampling: SamplingParams,
}

/// A state the executor stored (with [`RecurrentExecutorConfig::record`]): the boundary
/// and the state there, as stored.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredState {
    pub slot: Slot,
    pub len: u32,
    /// The tokens before `len`, read back through the slot's block tables.
    pub tokens: Vec<u32>,
    pub state: State,
}

/// What the executor sizes its memory by.
#[derive(Clone, Debug)]
pub struct Shape {
    pub vocab_size: usize,
    pub deltanet: DeltaNetSpec,
    /// Model layer indices of the DeltaNet layers.
    pub deltanet_layers: Vec<usize>,
    pub attention_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Floats an attention row keeps beside its keys and values (a sparse attention's
    /// indexer keys).
    pub index_width: usize,
    /// What the block size must be a multiple of.
    pub block_multiple: u32,
    pub mtp_layers: usize,
    /// Width of the target's rows as the head and the drafter read them.
    pub hidden_width: usize,
    pub ngram: Option<NgramShape>,
}

/// The n-gram injections' part of a [`Shape`].
#[derive(Clone, Copy, Debug, Default)]
pub struct NgramShape {
    pub injections: usize,
    /// Positions an injection's convolution reaches back.
    pub conv_history: usize,
    /// Token ids before a position its hash reads.
    pub context: u32,
}

/// One sequence of the target's pass: its tokens at positions `start..`, the token ids
/// before `start` the n-gram hash reads (arbitrary before position 0), the state at
/// `start` (advanced in place), the boundaries whose states it stores, and where those go.
pub struct Pass<'a> {
    pub slot: Slot,
    pub start: u32,
    pub toks: &'a [u32],
    pub history: &'a [u32],
    pub state: &'a mut State,
    pub writes: &'a [u32],
    pub snaps: &'a mut BTreeMap<u32, State>,
}

impl Pass<'_> {
    /// Whether the pass stores the state after its row `j`.
    pub fn writes_at(&self, j: usize) -> bool {
        self.writes.contains(&(self.start + j as u32 + 1))
    }

    /// The state stored after row `j`, which the layers fill in their order.
    pub fn snap(&mut self, j: usize) -> &mut State {
        self.snaps.entry(self.start + j as u32 + 1).or_default()
    }
}

/// What the target's pass gives per sequence: its rows as the head and the drafter read
/// them, and each position's recurrence inputs.
pub type PassOutput = (Matrix, Vec<Inputs>);

/// The drafter's logits at the rows asked for, and every row's output: what the next
/// draft step continues from.
pub struct DrafterOutput {
    pub logits: Matrix,
    pub hidden: Matrix,
}

/// A model with a recurrent state, as [`RecurrentExecutor`] runs it. Every computation is
/// the model crate's.
pub trait RecurrentModel: Send + Sync + 'static {
    /// The drafter's KV as the model's kernels take it.
    type DrafterKv: Default;

    fn shape(&self) -> Shape;

    /// What model layer `layer`'s DeltaNet recurrence reads.
    fn core(&self, layer: usize) -> CoreWeights<'_>;

    /// The target over each pass's tokens: every layer, from the pass's state, writing
    /// the attention layers' KV into its slot's pages. Every projection runs once over
    /// all the passes' rows; each pass's recurrence and attention run over its own state
    /// and KV, so its rows are the bits it gets alone. A pass's `snaps` get the states at
    /// each boundary in its `writes` the rows pass.
    fn target(
        &self,
        kv: &mut Kv,
        passes: &mut [Pass<'_>],
    ) -> Result<Vec<PassOutput>, ExecutorError>;

    /// The head's logits at rows of a [`PassOutput`].
    fn logits(&self, hidden: &Matrix) -> Matrix;

    /// The drafter's KV of `slot` over its `n` rows at positions `1..=n`.
    fn drafter_kv(&self, kv: &Kv, slot: Slot, n: u32) -> Self::DrafterKv;

    /// The drafter over rows after the `start` ones in `st`, which gains them: row `r`
    /// combines the token `toks[r]` with the target's row (or its own output)
    /// `hidden.row(r)`. Logits at the offsets `logits`.
    fn draft(
        &self,
        st: &mut Self::DrafterKv,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError>;

    /// [`Self::draft`] over the rows at positions `from..from + toks.len()`
    /// (`from >= 1`), written to the pages: row `s` consumes the token at `s` and the
    /// target's row at `s - 1`.
    fn draft_rows(
        &self,
        kv: &mut Kv,
        slot: Slot,
        from: u32,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError>;

    /// Draft `i` of a row, for position `pos`, from the drafter's logits there.
    fn draw(&self, i: usize, logits: Logits<'_>, params: &SamplingParams, pos: u32) -> u32;
}

/// The projections one DeltaNet layer's recurrence reads, over every pass's rows.
pub(crate) struct Projections {
    pub mixed: Matrix,
    pub z: Matrix,
    pub a: Matrix,
    pub b: Matrix,
}

/// The `di`-th DeltaNet layer over every pass's rows, each pass's over its own state: the
/// per-token core's output, before the output projection. Keeps each row's inputs and the
/// states at the boundaries the passes store.
pub(crate) fn deltanet_rows(
    spec: &DeltaNetSpec,
    core: &CoreWeights<'_>,
    di: usize,
    p: &Projections,
    passes: &mut [Pass<'_>],
    inputs: &mut [Vec<Inputs>],
) -> Matrix {
    let mut o = Matrix::zeros(p.mixed.rows, spec.value_dim());
    let mut r = 0;
    for (pass, kept) in passes.iter_mut().zip(inputs) {
        for (j, kept) in kept.iter_mut().enumerate() {
            let (mixed, a, b) = (p.mixed.row(r), p.a.row(r), p.b.row(r));
            let state = &mut pass.state.deltanet[di];
            let out = token_core(spec, state, mixed, p.z.row(r), a, b, core);
            o.row_mut(r).copy_from_slice(&out);
            (kept.deltanet).push((mixed.to_vec(), a.to_vec(), b.to_vec()));
            let state = pass.writes_at(j).then(|| pass.state.deltanet[di].clone());
            if let Some(state) = state {
                pass.snap(j).deltanet.push(state);
            }
            r += 1;
        }
    }
    o
}

/// One empty [`Inputs`] per row of each pass.
pub(crate) fn no_inputs(passes: &[Pass<'_>]) -> Vec<Vec<Inputs>> {
    (passes.iter())
        .map(|p| vec![Inputs::default(); p.toks.len()])
        .collect()
}

/// `rows` split into each pass's, beside its `inputs`.
pub(crate) fn per_pass(rows: &Matrix, inputs: Vec<Vec<Inputs>>) -> Vec<PassOutput> {
    let mut r = 0;
    (inputs.into_iter())
        .map(|kept| {
            let mine: Vec<usize> = (r..r + kept.len()).collect();
            r += kept.len();
            (rows.select_rows(&mine), kept)
        })
        .collect()
}

pub(crate) fn err(e: eidola_engine_model::Error) -> ExecutorError {
    ExecutorError(e.to_string())
}
