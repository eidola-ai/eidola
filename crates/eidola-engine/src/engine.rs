//! The scheduler: continuous batching with chunked prefill, a token budget, recompute
//! preemption, speculative decoding control flow, and request lifecycle.
//!
//! # A step
//!
//! 1. **Expiry.** If `sweep_interval_ms` has passed, expired prefix-cache entries are
//!    evicted (their blocks are zeroed by this step's maintenance).
//! 2. **Running sequences**, oldest arrival first. A decoding sequence (exactly one known
//!    token without KV) asks for `1 + k` query tokens (`k` drafts when speculative
//!    decoding is on; where the spec names steps, the width they give for the number of
//!    sequences running as the step begins, and for nothing else of them). A prefilling
//!    sequence asks for as many of its uncomputed tokens as the remaining token budget and
//!    `max_prefill_chunk` allow. KV for the request is allocated; when the pools (after evicting unreferenced cache entries) cannot supply
//!    it, the **newest-arrived** running sequence is preempted — its blocks released (its
//!    sealed prefix stays cached) and it returns to the waiting queue — until the
//!    allocation fits or the sequence itself was the one preempted. A sequence that does
//!    not fit alone ends with [`FinishReason::KvExhausted`].
//! 3. **Waiting sequences**, oldest arrival first, if nothing was preempted this step:
//!    admitted while a slot, budget, and KV for their first chunk are available. Admission
//!    is strictly first-come-first-served: the first request that does not fit blocks those
//!    behind it (no starvation of long prompts). One that would be a decode row the
//!    step's remaining budget cannot hold waits without being admitted at all.
//! 4. The batch is padded to the smallest captured [`Bucket`](crate::spec::Bucket) and
//!    executed together with all pending maintenance and table updates.
//! 5. **Commit.** Produced tokens are appended; the sequence finishes on an EOS or stop
//!    token, `max_tokens`, or the model length. KV beyond the accepted positions is rolled
//!    back, full blocks are sealed into the prefix cache, and finished sequences are
//!    released.
//!
//! Preempted sequences resume by recomputation: they are re-admitted with their prompt plus
//! the tokens generated so far, normally hitting their own sealed blocks in the prefix
//! cache. Because sampling draws are keyed by `(seed, position)` and the executor's KV is a
//! function of the token prefix alone, a preempted-and-resumed sequence produces exactly
//! the tokens an uninterrupted run would.
//!
//! The scheduler never prices anything, and the cached prompt tokens it reports are
//! never an input to a price. A request may instead *require* a cached prefix
//! ([`Request::required_cached_tokens`]): at its first admission, before anything of it is
//! computed, the engine looks up the hit it would get without changing the cache
//! ([`KvManager::lookup`]: with a host tier, only as much of it as the device can take
//! back) and refuses it ([`FinishReason::CachedPrefixMissing`]) if the hit is shorter.
//! Re-admission after a preemption does not check again.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use crate::executor::{Executor, ExecutorError, RowAux, RowState, SeqEntry, StateWrite, StepInput};
use crate::kv::{AwaitedSnapshot, CachePolicy, KvManager, Millis, PendingWork, Prefix, Release};
use crate::sampling::SamplingParams;
use crate::secret::Lineage;
use crate::span::{MethodMap, spans_are_valid};
use crate::spec::{AttentionKind, Bucket, ModelSpec};

/// Caller-chosen request identifier.
pub type RequestId = u64;

/// Prefix-cache scope of a request.
#[derive(Debug)]
pub enum CacheScope {
    /// The lineage derived from the client's conversation key: blocks are shared with
    /// later requests carrying the same lineage, within the cache lifetime, and held
    /// encrypted under its key while no request uses them.
    Keyed(Lineage),
    /// No key: a fresh random lineage, and everything the request sealed is purged when it
    /// finishes.
    Private,
}

/// A generation request in token space.
#[derive(Debug)]
pub struct Request {
    /// Identifier echoed in events.
    pub id: RequestId,
    /// Prompt tokens (non-empty).
    pub prompt: Vec<u32>,
    /// Sampling parameters (including the seed).
    pub sampling: SamplingParams,
    /// Maximum generated tokens (`>= 1`).
    pub max_tokens: u32,
    /// Extra token ids that end generation (in addition to the engine's EOS ids). The stop
    /// token is included in the output.
    pub stop_token_ids: Vec<u32>,
    /// Prefix-cache scope.
    pub cache: CacheScope,
    /// The prompt positions that must be served from the prefix cache at the request's
    /// first admission, or it is refused there with nothing computed
    /// ([`FinishReason::CachedPrefixMissing`]). 0 requires nothing. At most
    /// `prompt.len() - 1`: the final prompt token is always recomputed.
    pub required_cached_tokens: u32,
    /// The prompt's generated spans: token ranges an earlier turn of the conversation
    /// sampled, ascending and disjoint. They fix which positions an executor with a chunk
    /// grid runs serially ([`crate::span`]); with no grid they are not read. A wrong
    /// report can only cost the request prefix-cache hits.
    pub generated_spans: Vec<Range<u32>>,
    /// The length of the prompt, one this prompt begins with, that a later request is
    /// expected to go on from instead of from this one: where the prompt's first content
    /// no later turn repeats begins (the reasoning of a tool loop's earlier rounds), or the
    /// prompt that asked for the answer this one continues. The prefix cache keeps that
    /// boundary as long as this request's own. 0 if later requests
    /// go on from this prompt. A wrong report can only cost prefix-cache hits.
    pub resumed_prompt_tokens: u32,
}

/// Why a request finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// An EOS or stop token was produced.
    Stop,
    /// `max_tokens` or the model length was reached.
    Length,
    /// KV memory ran out: not even the sequence's minimum progress fits with every
    /// reclaimable block reclaimed and nothing else holding memory to wait for. A request
    /// continuing it has a prompt of the same tokens, so it would need at least as much
    /// memory and end the same way.
    KvExhausted,
    /// Cancelled by the caller.
    Cancelled,
    /// Refused at first admission: the prefix cache held fewer of the prompt's leading
    /// tokens than [`Request::required_cached_tokens`]. Nothing of the request was
    /// computed, and no block was mapped, promoted or decrypted for it.
    CachedPrefixMissing,
}

/// Progress for one request in one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    /// The request.
    pub id: RequestId,
    /// Tokens produced this step.
    pub tokens: Vec<u32>,
    /// Set when the request finished.
    pub finish: Option<FinishReason>,
    /// With `finish`: prompt positions served from the prefix cache at the request's first
    /// admission (usage detail for the client only; never an input to price). 0 otherwise.
    pub cached_prompt_tokens: u32,
}

/// Why a request was refused at submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// Prompt is empty.
    EmptyPrompt,
    /// Prompt plus one generated token exceeds the model length.
    TooLong,
    /// `max_tokens` is zero.
    ZeroMaxTokens,
    /// The id is already in use.
    DuplicateId,
    /// The prompt can never fit in KV memory.
    ExceedsCapacity,
    /// A prompt token is outside the sampleable vocabulary (a padded logit row, or no
    /// row at all): no tokenizer produces it.
    InvalidToken,
    /// The required cached prefix covers the final prompt token, which is always
    /// recomputed: no hit can satisfy it.
    UnsatisfiablePrefix,
    /// The generated spans are not ascending, disjoint, non-empty ranges within the
    /// prompt.
    InvalidSpans,
}

/// Why an [`Engine`] could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The executor's [`ModelSpec`] is inconsistent.
    Spec(String),
    /// The scheduler configuration, against the executor's spec, admits a sequence
    /// the scheduler could never step (it would be planned and skipped forever).
    Scheduler(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Spec(e) => write!(f, "invalid model spec: {e}"),
            ConfigError::Scheduler(e) => write!(f, "invalid scheduler configuration: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Scheduler configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Query tokens (host plus drafted) per step. Capped by the largest bucket.
    pub max_batched_tokens: u32,
    /// Sequences per step. Capped by the largest bucket and the state slots.
    pub max_seqs: u32,
    /// Largest prefill chunk for one sequence in one step.
    pub max_prefill_chunk: u32,
    /// Tokens that end every request.
    pub eos_token_ids: Vec<u32>,
    /// Use speculative decoding when the executor offers drafts.
    pub speculative: bool,
    /// Prefix-cache lifetime policy.
    pub cache: CachePolicy,
    /// Minimum interval between automatic expiry sweeps inside [`Engine::step`].
    pub sweep_interval_ms: Millis,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batched_tokens: 2048,
            max_seqs: 64,
            max_prefill_chunk: 2048,
            eos_token_ids: Vec::new(),
            speculative: true,
            cache: CachePolicy::default(),
            sweep_interval_ms: 1000,
        }
    }
}

#[derive(Debug)]
struct Sequence {
    /// The request; at submission its `cache` is moved into `lineage` and `keyed`, and
    /// its `prompt` into `tokens`.
    req: Request,
    /// The length of the request's prompt.
    prompt_len: u32,
    /// The request's lineage, dropped (its salt and key zeroed) when the request ends.
    lineage: Lineage,
    keyed: bool,
    /// The prompt, then the tokens generated so far.
    tokens: Vec<u32>,
    generated: u32,
    arrival: u64,
    cached_prompt_tokens: Option<u32>,
    preemptions: u32,
    /// With a chunk grid: the request's method map.
    methods: Option<MethodMap>,
    /// While waiting, the claim on the snapshot its hit would resume from
    /// ([`KvManager::await_snapshot`]).
    awaited: Option<AwaitedSnapshot>,
}

impl Sequence {
    /// What it asks the prefix cache for.
    fn prefix(&self) -> Prefix<'_> {
        Prefix {
            lineage: &self.lineage,
            tokens: &self.tokens,
            methods: self.methods.as_ref(),
        }
    }

    /// Gives back the sequence's claim on a snapshot, when it runs or ends.
    fn stop_awaiting(&mut self, kv: &mut KvManager) {
        if let Some(claim) = self.awaited.take() {
            kv.end_await(claim);
        }
    }
}

/// Whether a row's reservations fit, or the kind of pool that refused them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    Yes,
    /// A KV pool has no block for it.
    Kv,
    /// Its blocks fit; the state pool has no buffer for a state it must store.
    State,
}

#[derive(Debug)]
struct Planned {
    id: RequestId,
    entry: SeqEntry,
}

/// Draft depths [`Stats`] counts one by one, from 1; a deeper draft counts in its totals
/// only.
pub const DRAFT_DEPTHS: usize = 8;

/// Counters for tests and content-free metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Steps executed (including maintenance-only steps).
    pub steps: u64,
    /// Preemptions.
    pub preemptions: u64,
    /// Drafted tokens proposed.
    pub drafted: u64,
    /// Drafted tokens accepted.
    pub accepted: u64,
    /// Drafted tokens proposed at each depth (index 0 is depth 1): the drafting rows that
    /// drafted that deep.
    pub drafted_by_depth: [u64; DRAFT_DEPTHS],
    /// Drafted tokens accepted at each depth: the drafting rows that accepted that many
    /// drafts or more.
    pub accepted_by_depth: [u64; DRAFT_DEPTHS],
    /// Requests refused at first admission for a short prefix-cache hit.
    pub prefix_refusals: u64,
    /// Steps that ran at least one sequence.
    pub forward_steps: u64,
    /// Sequences those steps ran, summed over the steps.
    pub step_rows: u64,
    /// Positions computed by rows that were not decoding: prompts' uncached parts, and
    /// a preempted sequence's recomputation.
    pub prefill_tokens: u64,
    /// Tokens generated.
    pub generated_tokens: u64,
    /// Requests admitted for the first time (each with one prefix-cache lookup).
    pub admissions: u64,
    /// Prompt positions those admissions found in the prefix cache.
    pub prefix_hit_tokens: u64,
    /// Prompt positions they did not.
    pub prefix_miss_tokens: u64,
}

/// The host engine over one executor.
pub struct Engine<E: Executor> {
    exec: E,
    spec: ModelSpec,
    config: SchedulerConfig,
    kv: KvManager,
    seqs: HashMap<RequestId, Sequence>,
    waiting: BTreeMap<u64, RequestId>,
    running: BTreeMap<u64, RequestId>,
    next_arrival: u64,
    last_sweep: Option<Millis>,
    stats: Stats,
    largest: Bucket,
    /// Where the spec's draft steps stand.
    draft_step: usize,
}

impl<E: Executor> std::fmt::Debug for Engine<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("waiting", &self.waiting.len())
            .field("running", &self.running.len())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl<E: Executor> Engine<E> {
    /// An engine over `exec`.
    ///
    /// Refuses an inconsistent spec, and any scheduler configuration under which a
    /// sequence could never be stepped: every step must have room for at least one
    /// sequence, a prefill chunk of at least one token, and one decode row at its full
    /// `1 + k` cost (`k` drafts when speculation is on). Speculation is never silently
    /// turned off to make a configuration fit.
    pub fn new(exec: E, config: SchedulerConfig) -> Result<Self, ConfigError> {
        let spec = exec.spec().clone();
        spec.validate().map_err(ConfigError::Spec)?;
        let largest = *spec.buckets.last().expect("validated: at least one bucket");
        let kv = KvManager::new(&spec, config.cache);
        let engine = Self {
            exec,
            spec,
            config,
            kv,
            seqs: HashMap::new(),
            waiting: BTreeMap::new(),
            running: BTreeMap::new(),
            next_arrival: 0,
            last_sweep: None,
            stats: Stats::default(),
            largest,
            draft_step: 0,
        };
        engine.check_progress()?;
        engine.check_grid()?;
        Ok(engine)
    }

    /// The scheduler half of [`Engine::new`]'s validation.
    fn check_progress(&self) -> Result<(), ConfigError> {
        let err = |m: String| Err(ConfigError::Scheduler(m));
        if self.seat_budget() == 0 {
            return err(format!(
                "no sequence fits a step (max_seqs {}, largest bucket {} sequences)",
                self.config.max_seqs, self.largest.max_seqs
            ));
        }
        if self.config.max_prefill_chunk == 0 {
            return err("max_prefill_chunk must be non-zero".into());
        }
        let drafts = self.widest_drafts();
        let decode_row = 1 + drafts;
        if self.token_budget() < decode_row {
            return err(format!(
                "a decode row costs {decode_row} query tokens (1 + {drafts} drafts) but a step \
                 holds {} (max_batched_tokens {}, largest bucket {} tokens)",
                self.token_budget(),
                self.config.max_batched_tokens,
                self.largest.max_tokens
            ));
        }
        Ok(())
    }

    /// The chunk grid half of [`Engine::new`]'s validation: room in every step and prefill
    /// chunk for a whole chunk, since a chunked span is cut only at its grid points.
    fn check_grid(&self) -> Result<(), ConfigError> {
        let Some(g) = self.spec.chunk_grid() else {
            return Ok(());
        };
        if self.token_budget() < g || self.config.max_prefill_chunk < g {
            return Err(ConfigError::Scheduler(format!(
                "a step holds {} tokens and a prefill chunk {}, but a chunk is {g}",
                self.token_budget(),
                self.config.max_prefill_chunk
            )));
        }
        Ok(())
    }

    /// The executor (tests inspect the mock through this).
    pub fn executor(&self) -> &E {
        &self.exec
    }

    /// Has the executor zero what it holds of any request ([`Executor::clear`]), for a
    /// process about to end. The engine runs nothing afterwards.
    pub fn clear(&mut self) -> Result<bool, ExecutorError> {
        self.exec.clear()
    }

    /// The KV manager (tests check invariants through this).
    pub fn kv(&self) -> &KvManager {
        &self.kv
    }

    /// Counters.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Requests not yet finished.
    pub fn unfinished(&self) -> usize {
        self.seqs.len()
    }

    /// Requests waiting for a seat (never admitted, or preempted).
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Every claim on a snapshot belongs to a waiting request: none is left once the
    /// queue drains. Only a waiting sequence holds one, and no running one does.
    fn check_claims(&self) {
        if cfg!(debug_assertions) {
            let held = self.seqs.values().filter(|s| s.awaited.is_some()).count() as u64;
            debug_assert_eq!(
                self.kv.outstanding_claims(),
                held,
                "a claim outlived its request"
            );
            debug_assert!(
                self.running
                    .values()
                    .all(|id| self.seqs[id].awaited.is_none()),
                "a running request holds a claim"
            );
        }
    }

    /// Requests running.
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Idle-KV keys the engine holds: one per unfinished request (a waiting one included),
    /// one per running sequence, and those of the encryptions and decryptions waiting for
    /// the next step. Zero once every request has ended and pending maintenance has run
    /// ([`Engine::flush`]); the executor keeps none past a step.
    pub fn kv_keys_held(&self) -> usize {
        self.seqs.len() + self.kv.kv_keys_held()
    }

    /// Whether maintenance is waiting for a step ([`Engine::flush`] runs it).
    pub fn has_pending_maintenance(&self) -> bool {
        self.kv.has_pending_maintenance()
    }

    /// Cached prompt tokens at a request's first admission (informational; never priced).
    /// `Some` from that admission on: a caller waiting to learn whether a request with a
    /// required prefix was admitted or refused reads this.
    pub fn cached_prompt_tokens(&self, id: RequestId) -> Option<u32> {
        self.seqs.get(&id).and_then(|s| s.cached_prompt_tokens)
    }

    fn token_budget(&self) -> u32 {
        self.config.max_batched_tokens.min(self.largest.max_tokens)
    }

    fn seat_budget(&self) -> u32 {
        self.config
            .max_seqs
            .min(self.largest.max_seqs)
            .min(self.spec.num_state_slots)
    }

    fn widest_drafts(&self) -> u32 {
        if self.config.speculative {
            self.spec.max_draft_tokens
        } else {
            0
        }
    }

    /// Drafts a decode row asked for at the last step: the executor's width, or the one
    /// its draft steps gave, before any row was short of KV or near the model length.
    pub fn draft_width(&self) -> u32 {
        match &self.spec.draft_steps {
            Some(steps) if self.config.speculative => steps.width(self.draft_step),
            _ => self.widest_drafts(),
        }
    }

    /// The draft width of the step beginning now. It follows the number of running
    /// sequences alone: a width shows in every request's timing, and nothing of another
    /// request but that it runs may ([`DraftSteps`](crate::spec::DraftSteps)).
    fn next_draft_width(&mut self) -> u32 {
        if let Some(steps) = &self.spec.draft_steps {
            let running = u32::try_from(self.running.len()).unwrap_or(u32::MAX);
            self.draft_step = steps.after(self.draft_step, running);
        }
        self.draft_width()
    }

    /// Queues a request.
    pub fn submit(&mut self, mut req: Request) -> Result<(), SubmitError> {
        if req.prompt.is_empty() {
            return Err(SubmitError::EmptyPrompt);
        }
        if req.max_tokens == 0 {
            return Err(SubmitError::ZeroMaxTokens);
        }
        if req.prompt.len() >= self.spec.max_model_len as usize {
            return Err(SubmitError::TooLong);
        }
        if self.seqs.contains_key(&req.id) {
            return Err(SubmitError::DuplicateId);
        }
        if req.required_cached_tokens as usize >= req.prompt.len() {
            return Err(SubmitError::UnsatisfiablePrefix);
        }
        if !spans_are_valid(&req.generated_spans, req.prompt.len() as u32) {
            return Err(SubmitError::InvalidSpans);
        }
        if req
            .prompt
            .iter()
            .any(|&t| t >= self.spec.sampleable_vocab_size)
        {
            return Err(SubmitError::InvalidToken);
        }
        // The prompt (plus the first generated token) must fit in every full-attention pool
        // on its own; sliding-window pools are bounded by the window instead.
        let need = self.spec.blocks_for(req.prompt.len() as u32 + 1);
        if self
            .spec
            .kv_groups
            .iter()
            .any(|g| g.attention == AttentionKind::Full && g.num_blocks - 1 < need)
        {
            return Err(SubmitError::ExceedsCapacity);
        }
        let (lineage, keyed) = match std::mem::replace(&mut req.cache, CacheScope::Private) {
            CacheScope::Keyed(l) => (l, true),
            CacheScope::Private => (Lineage::fresh(), false),
        };
        let arrival = self.next_arrival;
        self.next_arrival += 1;
        let id = req.id;
        let tokens = std::mem::take(&mut req.prompt);
        let prompt_len = tokens.len() as u32;
        let methods = self
            .spec
            .chunk_grid()
            .map(|g| MethodMap::new(g, self.spec.block_size, prompt_len, &req.generated_spans));
        let awaited = if keyed {
            self.kv.await_snapshot(Prefix {
                lineage: &lineage,
                tokens: &tokens,
                methods: methods.as_ref(),
            })
        } else {
            None
        };
        self.seqs.insert(
            id,
            Sequence {
                req,
                prompt_len,
                lineage,
                keyed,
                tokens,
                generated: 0,
                arrival,
                cached_prompt_tokens: None,
                preemptions: 0,
                methods,
                awaited,
            },
        );
        self.waiting.insert(arrival, id);
        Ok(())
    }

    /// Cancels a request. Returns its final event if it was unfinished.
    pub fn cancel(&mut self, id: RequestId, now: Millis) -> Option<Event> {
        let mut seq = self.seqs.remove(&id)?;
        seq.stop_awaiting(&mut self.kv);
        if self.running.remove(&seq.arrival).is_some() {
            self.kv.release(id, Release::Finish, now);
        } else {
            self.waiting.remove(&seq.arrival);
            self.kv.forget(id);
        }
        self.check_claims();
        Some(Event {
            id,
            tokens: Vec::new(),
            finish: Some(FinishReason::Cancelled),
            cached_prompt_tokens: seq.cached_prompt_tokens.unwrap_or(0),
        })
    }

    /// Evicts expired prefix-cache entries now and, if that (or anything else) left
    /// maintenance pending, runs a maintenance-only step so freed memory is zeroed without
    /// waiting for traffic.
    pub fn sweep(&mut self, now: Millis) -> Result<(), ExecutorError> {
        self.kv.sweep(now);
        self.last_sweep = Some(now);
        self.flush()
    }

    /// Runs a maintenance-only step if any maintenance is pending: what a caller does
    /// when the last request ends (or is cancelled) and no step follows, so the blocks it
    /// left idle are encrypted, the ones it freed zeroed, and the keys those operations
    /// carried dropped, without waiting for traffic or the next sweep.
    pub fn flush(&mut self) -> Result<(), ExecutorError> {
        if self.kv.has_pending_maintenance() {
            let PendingWork {
                maintenance,
                table_updates,
                kv_keys,
            } = self.kv.take_pending();
            let step = StepInput {
                bucket: self.spec.buckets[0],
                maintenance,
                kv_keys,
                table_updates,
                seqs: Vec::new(),
                token_ids: Vec::new(),
                positions: Vec::new(),
                return_logits: false,
                aux: Vec::new(),
            };
            self.exec.execute(&step)?;
            self.stats.steps += 1;
        }
        Ok(())
    }

    fn preempt(&mut self, id: RequestId, now: Millis) {
        let seq = self.seqs.get_mut(&id).expect("running sequence");
        self.running.remove(&seq.arrival);
        self.waiting.insert(seq.arrival, id);
        seq.preemptions += 1;
        self.stats.preemptions += 1;
        self.kv.release(id, Release::Preempt, now);
        seq.awaited = self.kv.await_snapshot(seq.prefix());
    }

    /// Plans and executes one step. Returns the events it produced (empty when idle).
    pub fn step(&mut self, now: Millis) -> Result<Vec<Event>, ExecutorError> {
        if self
            .last_sweep
            .is_none_or(|t| now.saturating_sub(t) >= self.config.sweep_interval_ms)
        {
            self.kv.sweep(now);
            self.last_sweep = Some(now);
        }

        let mut budget = self.token_budget();
        let mut seats = self.seat_budget();
        let mut planned: Vec<Planned> = Vec::new();
        let mut events: Vec<Event> = Vec::new();
        let mut preempted_any = false;
        // Drafts per decode row: drops to 0 for the rest of the step once KV runs short
        // (see `allocate_row`).
        let mut k = self.next_draft_width();

        // Running sequences, oldest first.
        let order: Vec<(u64, RequestId)> = self.running.iter().map(|(a, i)| (*a, *i)).collect();
        for (arrival, id) in order {
            if !self.running.contains_key(&arrival) {
                continue; // preempted earlier in this loop
            }
            if seats == 0 || budget == 0 {
                break;
            }
            let Some((mut entry, mut cost)) = self.plan_row(id, budget, k) else {
                continue;
            };
            let mut scheduled = true;
            while !self.allocate_row(id, &mut entry, &mut cost, &mut planned, &mut budget, &mut k) {
                if self.running.len() == 1 {
                    // Alone, with every unreferenced cache entry already evicted, and not
                    // even plain decoding fits: this sequence can never grow further.
                    events.push(self.finish_now(id, FinishReason::KvExhausted, now));
                    scheduled = false;
                    break;
                }
                let (&victim_arrival, &victim) =
                    self.running.iter().next_back().expect("self is running");
                self.preempt(victim, now);
                preempted_any = true;
                if victim_arrival == arrival {
                    scheduled = false;
                    break;
                }
            }
            if scheduled {
                budget -= cost;
                seats -= 1;
                planned.push(Planned { id, entry });
            }
        }

        // Waiting sequences, strictly FCFS.
        if !preempted_any {
            // With a chunk grid, a sequence is admitted only into room for a whole chunk:
            // its first row may be one, and one that cannot run would have taken a slot
            // and mapped its hit only to give them back.
            let least = self.spec.chunk_grid().unwrap_or(1);
            while seats > 0 && budget >= least && self.kv.has_free_slot() {
                let Some((&arrival, &id)) = self.waiting.iter().next() else {
                    break;
                };
                let seq = &self.seqs[&id];
                // A required prefix is checked once, at first admission, by a lookup that
                // changes nothing and reports the hit admission would map (with a host
                // tier, no more than the device can take back): a request it refuses
                // never touches the cache.
                let required = match seq.cached_prompt_tokens {
                    None => seq.req.required_cached_tokens,
                    Some(_) => 0,
                };
                let mut hit = None;
                if required > 0 {
                    let found = self.kv.lookup(seq.prefix(), now);
                    if found < required {
                        events.push(self.refuse_prefix(arrival, id));
                        continue;
                    }
                    hit = Some(found);
                }
                // A request whose hit leaves only its last token is a decode row from
                // its first step, which runs whole or not at all. When the step has no
                // room left for it, it waits untouched: admitting it would take a slot,
                // promote and decrypt its hit and stamp its entries used, only to give
                // all of it back. The hit is the one the same pure lookup reports.
                let len = seq.tokens.len() as u32;
                if len > 1
                    && (len - 1).is_multiple_of(self.spec.block_size)
                    && 1 + self.decode_drafts(len, k) > budget
                    && hit.unwrap_or_else(|| self.kv.lookup(seq.prefix(), now)) == len - 1
                {
                    break;
                }
                let Some(cached) = self
                    .kv
                    .admit(id, seq.prefix(), seq.keyed, seq.prompt_len, now)
                else {
                    break;
                };
                debug_assert!(
                    required == 0 || hit == Some(cached),
                    "admission mapped the hit the lookup reported"
                );
                if seq.req.resumed_prompt_tokens > 0 {
                    let at = seq.req.resumed_prompt_tokens.min(seq.prompt_len);
                    self.kv.hold_point(id, at, now);
                }
                if cached < required {
                    // Unreachable while the lookup reports admission's hit; were it to
                    // fall short, what was mapped is given back.
                    self.kv.release(id, Release::Finish, now);
                    events.push(self.refuse_prefix(arrival, id));
                    continue;
                }
                let Some((mut entry, mut cost)) = self.plan_row(id, budget, k) else {
                    self.kv.release(id, Release::Preempt, now);
                    break;
                };
                let drafting = k;
                let drafts: Vec<u32> = planned.iter().map(|p| p.entry.num_drafts).collect();
                if !self.allocate_row(id, &mut entry, &mut cost, &mut planned, &mut budget, &mut k)
                {
                    self.kv.release(id, Release::Preempt, now);
                    // Drafts shed to make room for a request that is not admitted after
                    // all bought nothing: the planned rows take theirs back. Planning
                    // ends here, so `k` has no later reader.
                    if k < drafting {
                        self.restore_drafts(&mut planned, &drafts);
                    }
                    if self.running.is_empty() && planned.is_empty() {
                        // Nothing else holds memory: it can never be admitted.
                        self.waiting.remove(&arrival);
                        let mut seq = self.seqs.remove(&id).expect("waiting sequence");
                        seq.stop_awaiting(&mut self.kv);
                        self.kv.forget(id);
                        events.push(Event {
                            id,
                            tokens: Vec::new(),
                            finish: Some(FinishReason::KvExhausted),
                            cached_prompt_tokens: seq.cached_prompt_tokens.unwrap_or(0),
                        });
                    }
                    break;
                }
                let seq = self.seqs.get_mut(&id).expect("waiting sequence");
                seq.stop_awaiting(&mut self.kv);
                if seq.cached_prompt_tokens.is_none() {
                    seq.cached_prompt_tokens = Some(cached);
                    self.stats.admissions += 1;
                    self.stats.prefix_hit_tokens += u64::from(cached);
                    self.stats.prefix_miss_tokens += u64::from(seq.prompt_len - cached);
                }
                self.waiting.remove(&arrival);
                self.running.insert(arrival, id);
                budget -= cost;
                seats -= 1;
                planned.push(Planned { id, entry });
            }
        }

        self.check_claims();
        if planned.is_empty() && !self.kv.has_pending_maintenance() {
            return Ok(events);
        }
        events.extend(self.execute_and_commit(planned, now)?);
        Ok(events)
    }

    /// Ends a waiting request whose required cached prefix is not held.
    fn refuse_prefix(&mut self, arrival: u64, id: RequestId) -> Event {
        self.waiting.remove(&arrival);
        let mut seq = self.seqs.remove(&id).expect("waiting sequence");
        seq.stop_awaiting(&mut self.kv);
        self.kv.forget(id);
        self.stats.prefix_refusals += 1;
        Event {
            id,
            tokens: Vec::new(),
            finish: Some(FinishReason::CachedPrefixMissing),
            cached_prompt_tokens: 0,
        }
    }

    fn finish_now(&mut self, id: RequestId, reason: FinishReason, now: Millis) -> Event {
        let seq = self.seqs.remove(&id).expect("running sequence");
        self.running.remove(&seq.arrival);
        self.kv.release(id, Release::Finish, now);
        Event {
            id,
            tokens: Vec::new(),
            finish: Some(reason),
            cached_prompt_tokens: seq.cached_prompt_tokens.unwrap_or(0),
        }
    }

    /// Maps KV for a row being planned, and with a recurrent state reserves the buffers
    /// its state writes need ([`KvManager::reserve_state`]), shedding optional
    /// reservations under pressure.
    ///
    /// A row's **minimum progress unit** is one host token for a decode row, and for a
    /// prefill row the tokens up to the next block boundary: at most one new block per
    /// group, after which the block seals and sliding windows can recycle behind it. A
    /// chunked row's is one chunk, or what is left of its span when that is less.
    /// Anything beyond that is optional and is given up, in this order, each step
    /// followed by a retry:
    ///
    /// 1. **Drafts, across the whole step**, when a KV pool is what refused the row. The
    ///    first time a row's blocks do not fit, the step stops speculating: every row
    ///    already planned gives back its draft reservation ([`KvManager::shrink`], its
    ///    budget returned), this row drops its own, and later rows plan with none (`k`
    ///    becomes 0). Revoking all at once keeps the all-or-nothing rule (a row drafts
    ///    `k` or nothing) and makes a step under pressure a uniform plain decode. A row
    ///    only the state pool refused sheds no drafts: a draft holds no state buffer, so
    ///    giving drafts up could not make room for it.
    /// 2. **The prefill chunk**, cut to the minimum progress unit.
    /// 3. **This sequence's retention** ([`KvManager::unpin`]): the windows it keeps at its
    ///    branch and regeneration points for later requests' hits, which the sequence
    ///    itself never needs.
    ///
    /// Only when the minimum progress unit still does not fit does this return false;
    /// the caller then preempts the newest peer and retries, and a sequence that is
    /// alone ends with [`FinishReason::KvExhausted`], which therefore means exactly
    /// "cannot make minimum progress even holding every reclaimable block" (evictable
    /// cache entries are reclaimed by [`KvManager::allocate`] itself).
    fn allocate_row(
        &mut self,
        id: RequestId,
        entry: &mut SeqEntry,
        cost: &mut u32,
        planned: &mut [Planned],
        budget: &mut u32,
        k: &mut u32,
    ) -> bool {
        let refused = match self.fit(id, entry) {
            Fit::Yes => return true,
            refused => refused,
        };
        // 1. Drafts, step-wide.
        if refused == Fit::Kv && (*k > 0 || entry.num_drafts > 0) {
            *k = 0;
            for p in planned.iter_mut().filter(|p| p.entry.num_drafts > 0) {
                self.kv
                    .shrink(p.id, p.entry.context_len + p.entry.num_tokens);
                *budget += p.entry.num_drafts;
                p.entry.num_drafts = 0;
            }
            *cost -= entry.num_drafts;
            entry.num_drafts = 0;
            if self.fit(id, entry) == Fit::Yes {
                return true;
            }
        }
        // 2. The prefill chunk, down to the next block boundary (the next grid point or
        // span end, for a chunked row).
        let unit = match self.chunked_span(id, entry.context_len) {
            Some(span) => self
                .spec
                .chunk_grid()
                .expect("a chunked span has a grid")
                .min(span.end - entry.context_len),
            None => self.spec.block_size - entry.context_len % self.spec.block_size,
        };
        if entry.num_tokens > unit {
            let len = self.seqs[&id].tokens.len() as u32;
            *cost -= entry.num_tokens - unit;
            entry.num_tokens = unit;
            entry.sample = entry.context_len + unit == len;
            if self.fit(id, entry) == Fit::Yes {
                return true;
            }
        }
        // 3. This sequence's branch and regeneration retention.
        self.kv.unpin(id) && self.fit(id, entry) == Fit::Yes
    }

    /// Gives the planned rows back the draft reservations `drafts` records, row for row,
    /// after a step-wide shed that admitted nothing. The blocks the shed returned are
    /// still free (the request they were shed for has released everything it mapped),
    /// so every row maps its own again; were one not to, all stay plain, as a step
    /// drafts uniformly.
    fn restore_drafts(&mut self, planned: &mut [Planned], drafts: &[u32]) {
        let extent = |p: &Planned| p.entry.context_len + p.entry.num_tokens;
        for (i, (p, &d)) in planned.iter().zip(drafts).enumerate() {
            if d > 0 && !self.kv.allocate(p.id, extent(p) + d) {
                for (q, _) in planned[..i].iter().zip(drafts).filter(|(_, d)| **d > 0) {
                    self.kv.shrink(q.id, extent(q));
                }
                return;
            }
        }
        for (p, &d) in planned.iter_mut().zip(drafts) {
            p.entry.num_drafts = d;
        }
    }

    /// Maps the blocks of row `e` and reserves its state buffers, or holds nothing new
    /// and says which pool refused. A row whose blocks fit and whose state buffers do
    /// not gives the blocks back, so a smaller retry maps only what it needs.
    fn fit(&mut self, id: RequestId, e: &SeqEntry) -> Fit {
        if !self
            .kv
            .allocate(id, e.context_len + e.num_tokens + e.num_drafts)
        {
            return Fit::Kv;
        }
        if self.kv.reserve_state(id, e.context_len + e.num_tokens) {
            return Fit::Yes;
        }
        self.kv.shrink(id, e.context_len);
        Fit::State
    }

    /// Plans the row for a running (or just admitted) sequence within `budget` query tokens.
    fn plan_row(&self, id: RequestId, budget: u32, k: u32) -> Option<(SeqEntry, u32)> {
        let seq = &self.seqs[&id];
        let computed = self.kv.computed(id);
        let len = seq.tokens.len() as u32;
        let pending = len - computed;
        debug_assert!(pending >= 1);
        let (num_tokens, num_drafts) = if pending == 1 {
            // Never draft past the model length: the last written position is
            // `computed + drafts` and the output may grow by `drafts + 1`. Never draft
            // from position 0 either: there is no earlier state to draft from (seam rule
            // in `executor.rs`).
            let d = if computed == 0 {
                0
            } else {
                self.decode_drafts(len, k)
            };
            (1, d)
        } else if let Some(span) = self.chunked_span(id, computed) {
            // A chunked row runs to its span's end, or to the last grid point within the
            // step's budget and the prefill chunk; when not even one chunk fits, it waits.
            let g = (self.spec.chunk_grid()).expect("a chunked span has a grid");
            debug_assert!(
                computed.is_multiple_of(g),
                "a chunked row starts on the grid"
            );
            let room = budget.min(self.config.max_prefill_chunk);
            let rest = span.end - computed;
            let n = if rest <= room { rest } else { room / g * g };
            if n == 0 {
                return None;
            }
            return Some((self.entry(id, computed, n, 0, computed + n == len), n));
        } else {
            // With a window chain, a row ends by the next position that needs
            // full-depth state, so one row has one triangle to run toward. With a chunk
            // grid, a serial row ends where the next chunked span starts.
            let to_target = self
                .kv
                .next_target(id)
                .map_or(pending, |t| t + 1 - computed);
            let to_span = self.seqs[&id]
                .methods
                .as_ref()
                .map_or(pending, |m| m.run_end(computed).saturating_sub(computed));
            (
                pending
                    .min(self.config.max_prefill_chunk)
                    .min(to_target)
                    .min(to_span),
                0,
            )
        };
        let cost = num_tokens + num_drafts;
        if cost > budget {
            if pending == 1 {
                return None;
            }
            let n = budget;
            return Some((self.entry(id, computed, n, 0, n == pending), n));
        }
        let sample = computed + num_tokens == len;
        Some((
            self.entry(id, computed, num_tokens, num_drafts, sample),
            cost,
        ))
    }

    /// The chunked span holding `pos` of `id`'s sequence, if `pos` runs chunked.
    fn chunked_span(&self, id: RequestId, pos: u32) -> Option<Range<u32>> {
        self.seqs[&id].methods.as_ref()?.span_at(pos)
    }

    /// The drafts of a decode row past position 0 for a sequence of `len` known tokens,
    /// when a step drafts `k`.
    fn decode_drafts(&self, len: u32, k: u32) -> u32 {
        let room = self.spec.max_model_len.saturating_sub(len);
        k.min(room.saturating_sub(1))
    }

    fn entry(&self, id: RequestId, computed: u32, n: u32, drafts: u32, sample: bool) -> SeqEntry {
        SeqEntry {
            slot: self.kv.slot(id),
            token_start: 0,
            num_tokens: n,
            context_len: computed,
            num_drafts: if sample { drafts } else { 0 },
            sample,
            sampling: self.seqs[&id].req.sampling,
        }
    }

    fn execute_and_commit(
        &mut self,
        mut planned: Vec<Planned>,
        now: Millis,
    ) -> Result<Vec<Event>, ExecutorError> {
        let mut token_ids = Vec::new();
        let mut positions = Vec::new();
        let mut aux = Vec::with_capacity(planned.len());
        let history = self.spec.token_history as usize;
        for p in &mut planned {
            let seq = &self.seqs[&p.id];
            p.entry.token_start = token_ids.len() as u32;
            let start = p.entry.context_len as usize;
            let end = start + p.entry.num_tokens as usize;
            token_ids.extend_from_slice(&seq.tokens[start..end]);
            positions.extend(p.entry.context_len..p.entry.context_len + p.entry.num_tokens);
            let mut row_history = vec![0; history.saturating_sub(start)];
            row_history.extend_from_slice(&seq.tokens[start.saturating_sub(history)..start]);
            let chain_start = self.spec.window_chain.map(|_| {
                // The row's target: the retention point it is prefilling toward, or the
                // sequence's last known token.
                let last = seq.tokens.len() as u32 - 1;
                let target = self.kv.next_target(p.id).map_or(last, |t| t.min(last));
                (self.kv).chain_row(p.id, p.entry.context_len, end as u32, target)
            });
            let state = self.kv.state_row(p.id).map(|(base, writes)| RowState {
                base,
                writes: (writes.into_iter())
                    .map(|(len, buffer)| StateWrite { len, buffer })
                    .collect(),
                chunked: (seq.methods.as_ref()).is_some_and(|m| m.is_chunked(p.entry.context_len)),
            });
            aux.push(RowAux {
                chain_start,
                history: row_history,
                state,
            });
        }
        let rows = planned.len() as u32;
        let query: u32 = planned
            .iter()
            .map(|p| p.entry.num_tokens + p.entry.num_drafts)
            .sum();
        let bucket = self
            .spec
            .bucket_for(rows, query)
            .expect("budgets keep every batch within the largest bucket");
        let PendingWork {
            maintenance,
            table_updates,
            kv_keys,
        } = self.kv.take_pending();
        let step = StepInput {
            bucket,
            maintenance,
            kv_keys,
            table_updates,
            seqs: planned.iter().map(|p| p.entry).collect(),
            token_ids,
            positions,
            return_logits: false,
            aux,
        };
        let out = self.exec.execute(&step)?;
        self.stats.steps += 1;
        if rows > 0 {
            self.stats.forward_steps += 1;
            self.stats.step_rows += u64::from(rows);
        }
        // An executor that returns rows of another shape than the step asked for (one
        // token to `1 + num_drafts` for a row that samples, none for any other), or a
        // padded logit row, which has no token, has broken the seam contract: nothing it
        // produced in this step is committed.
        if out.num_tokens.len() != planned.len() {
            return Err(ExecutorError(format!(
                "returned {} rows for a step of {}",
                out.num_tokens.len(),
                planned.len()
            )));
        }
        for (row, p) in planned.iter().enumerate() {
            let n = out.num_tokens[row];
            let (least, most) = if p.entry.sample {
                (1, 1 + p.entry.num_drafts)
            } else {
                (0, 0)
            };
            let end = row * out.stride as usize + n as usize;
            if n < least || n > most || (n > 0 && (n > out.stride || end > out.tokens.len())) {
                return Err(ExecutorError(format!(
                    "returned {n} tokens for a row that produces {least} to {most}"
                )));
            }
        }
        let limit = self.spec.sampleable_vocab_size;
        for row in 0..planned.len() {
            if let Some(&t) = out.row(row).iter().find(|&&t| t >= limit) {
                return Err(ExecutorError(format!(
                    "returned token {t} outside the sampleable vocabulary ({limit})"
                )));
            }
        }

        let mut events = Vec::new();
        for (row, p) in planned.iter().enumerate() {
            let produced = out.row(row).to_vec();
            let e = p.entry;
            if e.sample && e.num_drafts > 0 {
                let accepted = produced.len() - 1;
                self.stats.drafted += e.num_drafts as u64;
                self.stats.accepted += accepted as u64;
                for depth in 0..(e.num_drafts as usize).min(DRAFT_DEPTHS) {
                    self.stats.drafted_by_depth[depth] += 1;
                    if depth < accepted {
                        self.stats.accepted_by_depth[depth] += 1;
                    }
                }
            }
            let id = p.id;
            let seq = self.seqs.get_mut(&id).expect("planned sequence");
            // A decode row feeds the last generated token; every other row computes
            // prompt positions (or recomputes a preempted sequence's).
            let decoding = e.num_tokens == 1
                && seq.generated > 0
                && e.context_len + 1 == seq.tokens.len() as u32;
            if !decoding {
                self.stats.prefill_tokens += u64::from(e.num_tokens);
            }
            let mut emitted = Vec::new();
            let mut finish = None;
            for &t in &produced {
                seq.tokens.push(t);
                seq.generated += 1;
                emitted.push(t);
                if self.config.eos_token_ids.contains(&t) || seq.req.stop_token_ids.contains(&t) {
                    finish = Some(FinishReason::Stop);
                } else if seq.generated >= seq.req.max_tokens
                    || seq.tokens.len() as u32 >= self.spec.max_model_len
                {
                    finish = Some(FinishReason::Length);
                }
                if finish.is_some() {
                    break;
                }
            }
            self.stats.generated_tokens += emitted.len() as u64;
            // KV is valid for the host tokens plus the accepted drafts.
            let accepted_drafts = produced.len().saturating_sub(1) as u32;
            let mut computed = e.context_len + e.num_tokens;
            if e.sample {
                computed += accepted_drafts;
            }
            let computed = computed.min(seq.tokens.len() as u32 - 1).max(e.context_len);
            self.kv.commit(id, computed, &seq.tokens, now);
            if let Some(reason) = finish {
                self.kv.release(id, Release::Finish, now);
                let seq = self.seqs.remove(&id).expect("sequence");
                self.running.remove(&seq.arrival);
                events.push(Event {
                    id,
                    tokens: emitted,
                    finish: Some(reason),
                    cached_prompt_tokens: seq.cached_prompt_tokens.unwrap_or(0),
                });
            } else if !emitted.is_empty() {
                events.push(Event {
                    id,
                    tokens: emitted,
                    finish: None,
                    cached_prompt_tokens: 0,
                });
            }
        }
        Ok(events)
    }
}
