//! The Qwen4 executor's chunked spans (`span_hybrid`) through the real engine, over the
//! fixture widened to the chunked forward's DeltaNet widths ([`fixture_hybrid`]): a
//! request's prompt outside its generated spans runs on the chunked forward in pieces on
//! the 64-position grid, everything else on the serial recurrence. Its logits are the
//! same bits whatever the step's budget and prefill chunk, whatever shares its batch and
//! when it arrives, at every draft width, with the recurrence overlapped or not; its
//! tokens are the same after a conversation's continuation hit, a branch's hit at a grid
//! point, a misreported span's miss, and a preemption. Generic over the device: the
//! planning host device (`tests/qwen4_host.rs`) and a GPU (`tests/qwen4_fast.rs`).
#![allow(dead_code)]
#![allow(clippy::single_range_in_vec_init)]

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use eidola_engine::engine::{CacheScope, Engine, Request, SchedulerConfig};
use eidola_engine::executor::{
    Executor, ExecutorError, SeqEntry, StateRow, StateWrite, StepAux, StepInput, StepOutput,
    TableUpdate,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{ModelSpec, NULL_STATE};
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{
    Qwen4CudaExecutor, Qwen4CudaExecutorConfig, ScratchBound, scratch_bound,
};
use eidola_engine_model::qwen4::Qwen4Model;

use super::pair::*;

/// The executor's chunk grid.
pub const GRID: u32 = 64;

/// How a run is set up.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub hybrid: bool,
    pub overlap: bool,
    pub k: u32,
    pub budget: u32,
    pub chunk: u32,
    pub blocks: u32,
}

impl Setup {
    /// The reference arrangement: chunked spans on, the recurrence in line, undrafted,
    /// whole prompts in one step.
    pub fn reference() -> Setup {
        Setup {
            hybrid: true,
            overlap: false,
            k: 0,
            budget: 512,
            chunk: 512,
            blocks: 1024,
        }
    }
}

/// The hybrid executor's configuration for `s` over `model`: few seats and state buffers
/// (a state image of the widened DeltaNet is 12 MB).
pub fn hybrid_config(model: &Qwen4Model, s: &Setup) -> Qwen4CudaExecutorConfig {
    let g = Geometry {
        blocks: s.blocks,
        buffers: 40,
        ..Geometry::plain(s.k)
    };
    let mut cfg = cuda_config_for(&g, model);
    cfg.num_state_slots = 8;
    cfg.record = false;
    cfg.span_hybrid = s.hybrid;
    cfg.dn_overlap = s.overlap;
    for b in &mut cfg.buckets {
        b.max_seqs = b.max_seqs.min(8);
        b.max_tokens = b.max_tokens.max(s.budget.min(512));
    }
    cfg
}

fn sched_of(s: &Setup) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: s.budget,
        max_seqs: 8,
        max_prefill_chunk: s.chunk,
        ..sched(s.chunk, s.k > 0)
    }
}

/// Prompt tokens that name a request: its first ones, which no other request shares.
const KEY_TOKENS: usize = 6;

/// The executor under the engine, every logits row it produces kept by its request (its
/// first [`KEY_TOKENS`] prompt tokens, from its row at position 0) and position; the memory
/// scan and the scratch bound after every step.
pub struct Rows<D: Qwen4Device> {
    pub inner: Qwen4CudaExecutor<D>,
    bound: ScratchBound,
    owner: HashMap<u32, Vec<u32>>,
    pub rows: BTreeMap<(Vec<u32>, u32), Vec<u32>>,
    /// Steps with a chunked row, and chunked rows.
    pub chunked_steps: u64,
    pub chunked_rows: u64,
}

impl<D: Qwen4Device> Executor for Rows<D> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.inner.chunk_grid()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        let mut s = step.clone();
        s.return_logits = true;
        let mut out = self.inner.execute(&s)?;
        let held = self.inner.scratch_held();
        assert!(
            held.within(&self.bound),
            "the scratch holds {held:?}, past its bound {:?}",
            self.bound
        );
        let chunked = step.aux.chunked.iter().filter(|&&c| c).count() as u64;
        self.chunked_rows += chunked;
        self.chunked_steps += u64::from(chunked > 0);
        for e in &step.seqs {
            if e.context_len == 0 {
                let start = e.token_start as usize;
                let n = (e.num_tokens as usize).min(KEY_TOKENS);
                self.owner
                    .insert(e.slot, step.token_ids[start..start + n].to_vec());
            }
        }
        let logits = out.logits.take().expect("logits were asked for");
        for (e, rows) in step.seqs.iter().zip(logits) {
            let Some(owner) = self.owner.get(&e.slot).cloned() else {
                continue;
            };
            let last = e.context_len + e.num_tokens - 1;
            for (j, row) in (0u32..).zip(&rows) {
                let bits: Vec<u32> = row.iter().map(|v| v.to_bits()).collect();
                self.rows.insert((owner.clone(), last + j), bits);
            }
        }
        if !step.return_logits {
            out.logits = None;
        }
        Ok(out)
    }
}

/// One engine over the hybrid executor.
pub struct Run<D: Qwen4Device> {
    pub eng: Engine<Rows<D>>,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
}

impl<D: Qwen4Device> Run<D> {
    pub fn new(model: &Arc<Qwen4Model>, dev: D, s: &Setup) -> Self {
        let cfg = hybrid_config(model, s);
        let bound = scratch_bound(
            model.config(),
            &cfg,
            dev.profile(),
            dev.q4_grouped_workspace(),
        )
        .expect("the scratch bound");
        let mut inner = Qwen4CudaExecutor::new(dev, model, cfg).expect("the executor");
        on_thread_path(&mut inner);
        let ex = Rows {
            inner,
            bound,
            owner: HashMap::new(),
            rows: BTreeMap::new(),
            chunked_steps: 0,
            chunked_rows: 0,
        };
        Run {
            eng: Engine::new(ex, sched_of(s)).expect("a valid configuration"),
            now: 0,
            outputs: HashMap::new(),
        }
    }

    pub fn submit(&mut self, req: Request) {
        self.outputs.insert(req.id, Vec::new());
        self.eng.submit(req).expect("submit");
    }

    pub fn step(&mut self) {
        let before = rung_steps(&self.eng.executor().inner);
        for e in self.eng.step(self.now).expect("step") {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
        }
        self.now += 1;
        count_rung_steps(&self.eng.executor().inner, before);
        scan(self.eng.kv(), &self.eng.executor().inner);
    }

    pub fn run(&mut self) {
        let mut guard = 0;
        while self.eng.unfinished() > 0 {
            self.step();
            guard += 1;
            assert!(guard < 100_000, "no progress");
        }
        self.eng.flush().expect("flush");
        scan(self.eng.kv(), &self.eng.executor().inner);
    }

    pub fn rows(&self) -> &BTreeMap<(Vec<u32>, u32), Vec<u32>> {
        &self.eng.executor().rows
    }
}

/// A request with generated spans.
pub fn spanned(
    id: u64,
    prompt: Vec<u32>,
    spans: Vec<Range<u32>>,
    sampling: SamplingParams,
    max_tokens: u32,
    cache: CacheScope,
) -> Request {
    Request {
        generated_spans: spans,
        ..request(id, prompt, sampling, max_tokens, cache)
    }
}

/// A copy of `r`.
pub fn copy(r: &Request) -> Request {
    Request {
        id: r.id,
        prompt: r.prompt.clone(),
        sampling: r.sampling,
        max_tokens: r.max_tokens,
        required_cached_tokens: r.required_cached_tokens,
        generated_spans: r.generated_spans.clone(),
        stop_token_ids: r.stop_token_ids.clone(),
        cache: match &r.cache {
            CacheScope::Keyed(l) => CacheScope::Keyed(l.clone()),
            CacheScope::Private => CacheScope::Private,
        },
    }
}

/// The probe: 300 prompt positions with two generated spans, so its prompt holds chunked
/// spans that start on the grid, end off it, and end at the prompt's end.
const PROBE: u64 = 1000;
const SAMPLED: u64 = 2000;
const PROBE_TOKENS: u32 = 10;

/// A prompt whose first token names it.
fn prompt(rng: &mut TestRng, id: u64, len: usize) -> Vec<u32> {
    let mut p = rng.tokens(len, VOCAB);
    p[0] = u32::try_from(id % u64::from(VOCAB)).expect("a token");
    p
}

fn probe_prompt() -> Vec<u32> {
    prompt(&mut TestRng(4243), 1, 300)
}

fn probe_spans() -> Vec<Range<u32>> {
    vec![100..160, 230..250]
}

pub fn probe() -> Request {
    spanned(
        PROBE,
        probe_prompt(),
        probe_spans(),
        SamplingParams::greedy(),
        PROBE_TOKENS,
        CacheScope::Private,
    )
}

fn sampled_probe() -> Request {
    let mut p = probe_prompt();
    p[0] = 2;
    spanned(
        SAMPLED,
        p,
        probe_spans(),
        SamplingParams::new(0.9, 8, 0.95, 0.02, 0x5eed).expect("params"),
        PROBE_TOKENS,
        CacheScope::Private,
    )
}

/// Requests sharing the probe's batch: every sampling kind; with spans of their own,
/// without (a raw prompt: chunked whole), and too short for a chunk.
pub fn others(rng: &mut TestRng, n: u64) -> Vec<Request> {
    (0..n)
        .map(|i| {
            let id = 10 + i;
            let len = match i % 3 {
                0 => 70 + usize::try_from(rng.below(140)).expect("small"),
                1 => 130 + usize::try_from(rng.below(60)).expect("small"),
                _ => 9 + usize::try_from(rng.below(20)).expect("small"),
            };
            let len32 = u32::try_from(len).expect("small");
            let spans = match i % 3 {
                0 => vec![len32 / 3..len32 / 2],
                _ => Vec::new(),
            };
            spanned(
                id,
                prompt(rng, id, len),
                spans,
                params(id),
                4 + u32::try_from(rng.below(8)).expect("small"),
                CacheScope::Private,
            )
        })
        .collect()
}

/// What a request's run gives: its tokens and its logits rows by position.
type Seen = (Vec<u32>, BTreeMap<u32, Vec<u32>>);

fn seen<D: Qwen4Device>(r: &Run<D>, req: &Request) -> Seen {
    let owner = req.prompt[..KEY_TOKENS].to_vec();
    let rows = r
        .rows()
        .iter()
        .filter(|((o, _), _)| *o == owner)
        .map(|((_, p), b)| (*p, b.clone()))
        .collect();
    (r.outputs[&req.id].clone(), rows)
}

/// `got`'s tokens `want`'s, and every logits row both have the same bits.
fn same(got: &Seen, want: &Seen, what: &str) {
    assert_eq!(got.0, want.0, "{what}: tokens");
    let mut n = 0;
    for (p, bits) in &got.1 {
        if let Some(w) = want.1.get(p) {
            assert!(w == bits, "{what}: the logits at position {p}");
            n += 1;
        }
    }
    assert!(n >= 1, "{what}: no logits row compared");
}

/// `reqs` alone in the reference arrangement, each.
fn alone<D: Qwen4Device>(
    model: &Arc<Qwen4Model>,
    make: &dyn Fn() -> D,
    s: &Setup,
    req: &Request,
) -> Seen {
    let mut r = Run::new(model, make(), s);
    r.submit(copy(req));
    r.run();
    seen(&r, req)
}

/// The probe's and the sampled probe's logits the same bits, and their tokens the same,
/// whatever the step's budget and chunk, whatever shares the batch and when the probe
/// arrives, at draft widths 0 and 3, the recurrence overlapped or not; and the chunked
/// spans' values not the serial recurrence's (the chunked forward ran).
pub fn budgets_and_interleavings<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_hybrid();
    let reference = Setup::reference();
    let want = alone(&model, make, &reference, &probe());
    let want_sampled = alone(&model, make, &reference, &sampled_probe());
    let serial = alone(
        &model,
        make,
        &Setup {
            hybrid: false,
            ..reference
        },
        &probe(),
    );
    let last = u32::try_from(probe_prompt().len()).expect("small") - 1;
    assert!(
        want.1[&last] != serial.1[&last],
        "the prompt's logits are the serial recurrence's: no chunked piece ran"
    );
    let cases: &[(u32, u32, u32, u64, bool, bool)] = &[
        // (k, budget, chunk, others, late, overlap)
        (0, 512, 512, 4, false, false),
        (0, 64, 64, 0, false, false),
        (0, 160, 100, 4, true, true),
        (0, 256, 64, 4, false, true),
        (3, 512, 512, 0, false, false),
        (3, 64, 64, 4, true, false),
        (3, 200, 128, 4, false, true),
        (3, 100, 100, 4, true, true),
    ];
    for &(k, budget, chunk, n, late, overlap) in cases {
        let s = Setup {
            k,
            budget,
            chunk,
            overlap,
            ..reference
        };
        let what = format!(
            "width {k}, budget {budget}, chunk {chunk}, {n} others (late {late}), overlap \
             {overlap}"
        );
        let mut r = Run::new(&model, make(), &s);
        let mut rng = TestRng(u64::from(k) * 1000 + u64::from(budget) + n);
        if !late {
            r.submit(probe());
            r.submit(sampled_probe());
        }
        for o in others(&mut rng, n) {
            r.submit(o);
        }
        if late {
            for _ in 0..3 {
                r.step();
            }
            r.submit(probe());
            r.submit(sampled_probe());
        }
        r.run();
        same(&seen(&r, &probe()), &want, &what);
        same(&seen(&r, &sampled_probe()), &want_sampled, &what);
        assert!(r.eng.executor().chunked_rows > 0, "{what}: no chunked row");
        if k > 0 {
            assert!(r.eng.stats().drafted > 0, "{what}: nothing drafted");
        }
    }
}

/// Every request of a batch the same bits with the recurrence overlapped and in line.
pub fn overlap_on_and_off<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_hybrid();
    let run = |overlap: bool| {
        let s = Setup {
            overlap,
            k: 3,
            budget: 200,
            chunk: 128,
            ..Setup::reference()
        };
        let mut r = Run::new(&model, make(), &s);
        let reqs: Vec<Request> = std::iter::once(probe())
            .chain(others(&mut TestRng(78), 5))
            .collect();
        for q in &reqs {
            r.submit(copy(q));
        }
        r.run();
        assert!(r.eng.executor().chunked_steps > 0, "no chunked step");
        (r.outputs.clone(), r.rows().clone())
    };
    let (on, off) = (run(true), run(false));
    assert_eq!(on.0.len(), 6);
    assert_eq!(on.0, off.0, "tokens");
    assert!(on.1 == off.1, "logits");
}

/// A conversation's next turn hits at its continuation point (the turn's generated
/// tokens marked as such) and its tokens are a cold run's; a misreported span costs the
/// hit past the earlier turn's prompt, not the tokens; a branch inside a chunked span
/// keeps its branch point at the grid point before it, where the next branch hits. At
/// draft widths 0 and 3.
pub fn hits_and_continuations<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_hybrid();
    for k in [0u32, 3] {
        let s = Setup {
            k,
            budget: 256,
            chunk: 256,
            ..Setup::reference()
        };
        let cold = |req: &Request| {
            let mut r = Run::new(&model, make(), &s);
            let mut req = copy(req);
            req.cache = CacheScope::Private;
            let id = req.id;
            r.submit(req);
            r.run();
            r.outputs[&id].clone()
        };
        let mut rng = TestRng(900 + u64::from(k));
        let first = prompt(&mut rng, 21, 300);
        let spans1 = vec![40..70];
        let mut r = Run::new(&model, make(), &s);
        r.submit(spanned(
            21,
            first.clone(),
            spans1.clone(),
            SamplingParams::greedy(),
            12,
            keyed(5),
        ));
        r.run();
        let out1 = r.outputs[&21].clone();

        // The next turn: the turn's tokens generated, then new ones.
        let mut next = first.clone();
        next.extend(&out1);
        let end = u32::try_from(next.len()).expect("small");
        next.extend(rng.tokens(40, VOCAB));
        let mut spans2 = spans1.clone();
        spans2.push(300..end);
        let turn = spanned(
            22,
            next.clone(),
            spans2,
            SamplingParams::greedy(),
            8,
            keyed(5),
        );
        let hits = r.eng.stats().prefix_hit_tokens;
        r.submit(copy(&turn));
        r.run();
        let hit = r.eng.stats().prefix_hit_tokens - hits;
        assert!(
            hit >= u64::from(end - 1) / 4 * 4,
            "width {k}: the turn hit {hit} positions, not at its continuation point"
        );
        assert_eq!(
            r.outputs[&22],
            cold(&turn),
            "width {k}: the turn after its hit"
        );

        // The same turn misreporting its generated tokens as prompt ones.
        let lie = spanned(
            23,
            next.clone(),
            spans1.clone(),
            SamplingParams::greedy(),
            8,
            keyed(5),
        );
        let hits = r.eng.stats().prefix_hit_tokens;
        r.submit(copy(&lie));
        r.run();
        let hit = r.eng.stats().prefix_hit_tokens - hits;
        assert!(
            hit <= 300,
            "width {k}: a misreported turn hit {hit} positions, past the earlier prompt"
        );
        assert_eq!(
            r.outputs[&23],
            cold(&lie),
            "width {k}: the misreported turn"
        );

        // Two branches at 250, inside the chunked span from 128: the first keeps its
        // branch point at the grid point before it, where the second hits.
        for id in [24u64, 25] {
            let mut fork = first[..250].to_vec();
            fork.push((first[250] + 1 + u32::try_from(id).expect("small")) % VOCAB);
            fork.extend(rng.tokens(30, VOCAB));
            let branch = spanned(
                id,
                fork,
                spans1.clone(),
                SamplingParams::greedy(),
                8,
                keyed(5),
            );
            let hits = r.eng.stats().prefix_hit_tokens;
            r.submit(copy(&branch));
            r.run();
            let hit = r.eng.stats().prefix_hit_tokens - hits;
            if id == 25 {
                assert_eq!(
                    hit, 192,
                    "width {k}: the branch hit {hit} positions, not at the grid point"
                );
            }
            assert_eq!(r.outputs[&id], cold(&branch), "width {k}: branch {id}");
        }
    }
}

/// Requests preempted for blocks run their prompts' chunked spans again, and give their
/// tokens alone. At draft widths 0 and 3.
pub fn preemption<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_hybrid();
    for k in [0u32, 3] {
        let s = Setup {
            k,
            budget: 256,
            chunk: 128,
            blocks: 150,
            ..Setup::reference()
        };
        let mut rng = TestRng(1300 + u64::from(k));
        let reqs: Vec<Request> = (0..3u64)
            .map(|i| {
                spanned(
                    30 + i,
                    prompt(&mut rng, 30 + i, 250),
                    vec![60..90],
                    params(i),
                    24,
                    CacheScope::Private,
                )
            })
            .collect();
        let mut r = Run::new(&model, make(), &s);
        for q in &reqs {
            r.submit(copy(q));
        }
        r.run();
        assert!(
            r.eng.stats().preemptions > 0,
            "width {k}: nothing was preempted"
        );
        for q in &reqs {
            let want = alone(&model, make, &Setup { blocks: 1024, ..s }, q);
            assert_eq!(
                r.outputs[&q.id], want.0,
                "width {k}: request {} after its preemption",
                q.id
            );
        }
    }
}

/// A hand-built step of slot 0: its first position, its length, its rows' chunked flags
/// and its state writes `(length, buffer)`.
pub type HandStep = (u32, u32, Vec<bool>, Vec<(u32, u32)>);

/// The inputs of `steps` of `slot` in order, each over the last state written before it,
/// position `p` holding token `token(p)` and the slot's blocks numbered from
/// `512 * slot + 1`.
pub fn hand_steps<D: Qwen4Device>(
    ex: &Qwen4CudaExecutor<D>,
    slot: u32,
    steps: &[HandStep],
    token: &dyn Fn(u32) -> u32,
) -> Vec<StepInput> {
    let bs = ex.config().block_size;
    let groups = u32::try_from(ex.spec().kv_groups.len()).expect("small");
    let mut base = (NULL_STATE, 0);
    steps
        .iter()
        .map(|(c, n, chunked, writes)| {
            let (c, n) = (*c, *n);
            let s = StepInput {
                bucket: *ex.spec().buckets.last().expect("a bucket"),
                maintenance: Vec::new(),
                kv_keys: Vec::new(),
                table_updates: (0..groups)
                    .flat_map(|group| {
                        (c / bs..(c + n).div_ceil(bs)).map(move |index| TableUpdate {
                            slot,
                            group,
                            index,
                            block: 512 * slot + index + 1,
                        })
                    })
                    .collect(),
                seqs: vec![SeqEntry {
                    slot,
                    token_start: 0,
                    num_tokens: n,
                    context_len: c,
                    num_drafts: 0,
                    sample: true,
                    sampling: SamplingParams::greedy(),
                }],
                token_ids: (c..c + n).map(token).collect(),
                positions: (c..c + n).collect(),
                return_logits: false,
                aux: StepAux {
                    history_ids: vec![0; ex.spec().token_history as usize],
                    state_rows: vec![StateRow {
                        base: base.0,
                        base_len: base.1,
                    }],
                    state_writes: writes
                        .iter()
                        .map(|&(len, buffer)| StateWrite {
                            row: 0,
                            buffer,
                            len,
                        })
                        .collect(),
                    chunked: chunked.clone(),
                    ..StepAux::default()
                },
            };
            if let Some(&(len, buffer)) = writes.last() {
                base = (buffer, len);
            }
            s
        })
        .collect()
}

/// A chunked span ending inside a chunk leaves the same KV in the blocks before its end
/// as one whose chunk runs on past it: positions 0..80 chunked to a span end at 80, and
/// the same tokens chunked on to 128 with other tokens after 80, fill blocks covering
/// 0..80 with the same bits in every KV group. Block hashes cannot tell the two apart
/// (each block's positions have the same methods), so a block's cached KV, and the nonce
/// its hash derives, would otherwise name two contents. A token changed at 70 changes
/// the block holding it, so the comparison sees the KV.
pub fn partial_chunk_blocks<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_hybrid();
    let cfg = hybrid_config(&model, &Setup::reference());
    let vocab = u32::try_from(model.config().vocab_size).expect("a small vocabulary");
    let g = GRID;
    let end = g + 16;
    let run = |tail: u32, token: &dyn Fn(u32) -> u32| {
        let mut ex = Qwen4CudaExecutor::new(make(), &model, cfg.clone()).expect("the executor");
        let steps = [
            (0, g, vec![true], vec![(g, 1)]),
            (g, tail, vec![true], vec![(g + tail, 2)]),
        ];
        for s in hand_steps(&ex, 0, &steps, token) {
            ex.execute(&s).expect("a step");
        }
        ex
    };
    let shared = |p: u32| (p * 37 + 11) % vocab;
    let after = |p: u32| {
        if p < end {
            shared(p)
        } else {
            (p * 101 + 5) % vocab
        }
    };
    let short = run(end - g, &shared);
    let long = run(g, &after);
    let changed = run(g, &|p| {
        if p == 70 {
            (shared(p) + 1) % vocab
        } else {
            after(p)
        }
    });
    let bs = cfg.block_size;
    let groups = u32::try_from(short.spec().kv_groups.len()).expect("small");
    for group in 0..groups {
        for index in 0..end / bs {
            let (a, b) = (
                short.block_image(group, index + 1),
                long.block_image(group, index + 1),
            );
            assert!(
                a.iter().any(|&w| w != 0),
                "group {group} block {index}: empty"
            );
            assert!(
                a == b,
                "group {group}: the block of positions {}..{} differs between a span \
                 ending at {end} and one running on",
                index * bs,
                (index + 1) * bs
            );
        }
        let at70 = 70 / bs + 1;
        assert!(
            long.block_image(group, at70) != changed.block_image(group, at70),
            "group {group}: a changed token left its block's KV as it was"
        );
    }
}

/// One step of the rows of `steps`, in order (each a one-row step of its own slot).
pub fn joined_step(steps: Vec<StepInput>) -> StepInput {
    let mut it = steps.into_iter();
    let mut all = it.next().expect("a step");
    for s in it {
        let row = u32::try_from(all.seqs.len()).expect("small");
        let start = u32::try_from(all.token_ids.len()).expect("small");
        all.table_updates.extend(s.table_updates);
        all.seqs.extend(s.seqs.into_iter().map(|e| SeqEntry {
            token_start: start + e.token_start,
            ..e
        }));
        all.token_ids.extend(s.token_ids);
        all.positions.extend(s.positions);
        all.aux.history_ids.extend(s.aux.history_ids);
        all.aux.state_rows.extend(s.aux.state_rows);
        all.aux
            .state_writes
            .extend(s.aux.state_writes.into_iter().map(|w| StateWrite {
                row: row + w.row,
                ..w
            }));
        all.aux.chunked.extend(s.aux.chunked);
    }
    all
}

/// With the recurrence overlapped, a step whose chunked forward fails still joins the
/// side stream before it returns the failure: the device sees the fork, the side's
/// recurrence, the refused chunked forward and the join, in that order, in a step of a
/// chunked row beside a serial one.
pub fn overlap_joins_on_failure(dev: eidola_engine_cuda::qwen::host::HostDevice) {
    let model = fixture_hybrid();
    let cfg = Qwen4CudaExecutorConfig {
        dn_overlap: true,
        ..hybrid_config(&model, &Setup::reference())
    };
    let mut ex = Qwen4CudaExecutor::new(dev, &model, cfg).expect("the executor");
    let chunked = hand_steps(&ex, 0, &[(0, GRID, vec![true], vec![(GRID, 1)])], &|p| {
        p + 1
    });
    let serial = hand_steps(&ex, 1, &[(0, 3, vec![false], vec![])], &|p| p + 7);
    let step = joined_step(chunked.into_iter().chain(serial).collect());
    ex.device().refuse_family(Some("qwen4_gdn_chunk"));
    ex.device().start_log();
    let e = ex.execute(&step).expect_err("a refused chunked forward");
    let log = ex.device().take_log();
    let at = |what: &str| log.iter().position(|c| c.starts_with(what));
    let (fork, rec, chunk, join) = (
        at("fork").expect("a fork"),
        at("dn_rec").expect("the side's recurrence"),
        at("qwen4_gdn_chunk").expect("the chunked forward"),
        at("join").unwrap_or_else(|| panic!("no join after {e}: {log:?}")),
    );
    assert!(fork < rec && rec < chunk && chunk < join, "{log:?}");
    assert!(
        !log[join..].iter().any(|c| c.starts_with("qwen4_dn_out")),
        "{log:?}"
    );
}
