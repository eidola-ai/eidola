//! The Qwen4 executor's fast profile alone through the real engine, over the fixture
//! widened to the fast attention's head width ([`fixture_d256`]): one greedy request's
//! tokens are the same whatever shares its batch, however its prompt is chunked, with a
//! prefix-cache hit or without, at every draft width, and after an idle scrub, and a
//! seeded sampled request's whatever its batch, chunking and draft width; every
//! request's logits are the same bits whatever the step's token budget and prefill
//! chunk; the memory scan holds after every step. Generic over the device: the planning host device
//! (`tests/qwen4_host.rs`) and a GPU (`tests/qwen4_fast.rs`).
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use eidola_engine::engine::{CacheScope, Engine, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutor;
use eidola_engine_model::qwen4::Qwen4Model;

use super::pair::*;

/// The fast executor alone, the memory scan after every step.
pub struct Solo<D: Qwen4Device> {
    pub eng: Engine<Qwen4CudaExecutor<D>>,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
}

impl<D: Qwen4Device> Solo<D> {
    pub fn new(model: &Arc<Qwen4Model>, dev: D, k: u32, sched: SchedulerConfig) -> Self {
        Self::sampling_from(model, dev, k, sched, None)
    }

    /// [`Solo::new`] sampling from the first `sampleable` ids, if given.
    pub fn sampling_from(
        model: &Arc<Qwen4Model>,
        dev: D,
        k: u32,
        sched: SchedulerConfig,
        sampleable: Option<u32>,
    ) -> Self {
        let mut cfg = cuda_config_for(&Geometry::plain(k), model);
        cfg.record = false;
        if let Some(n) = sampleable {
            cfg.sampleable_vocab_size = n;
        }
        let mut ex = Qwen4CudaExecutor::new(dev, model, cfg).expect("the executor");
        on_thread_path(&mut ex);
        Solo {
            eng: Engine::new(ex, sched).expect("a valid configuration"),
            now: 0,
            outputs: HashMap::new(),
        }
    }

    pub fn submit(&mut self, req: eidola_engine::engine::Request) {
        self.outputs.insert(req.id, Vec::new());
        self.eng.submit(req).expect("submit");
    }

    pub fn step(&mut self) {
        let before = rung_steps(self.eng.executor());
        for e in self.eng.step(self.now).expect("step") {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
        }
        self.now += 1;
        count_rung_steps(self.eng.executor(), before);
        scan(self.eng.kv(), self.eng.executor());
    }

    pub fn run(&mut self) {
        let mut guard = 0;
        while self.eng.unfinished() > 0 {
            self.step();
            guard += 1;
            assert!(guard < 100_000, "no progress");
        }
        self.eng.flush().expect("flush");
        scan(self.eng.kv(), self.eng.executor());
    }
}

/// The probe: past the indexer's budget, so its sparse rows read a strict selection.
const PROBE: u64 = 1000;
const PROBE_LEN: usize = 61;
const PROBE_TOKENS: u32 = 12;

fn probe_prompt() -> Vec<u32> {
    TestRng(4242).tokens(PROBE_LEN, VOCAB)
}

fn probe(id: u64, cache: CacheScope) -> eidola_engine::engine::Request {
    request(
        id,
        probe_prompt(),
        SamplingParams::greedy(),
        PROBE_TOKENS,
        cache,
    )
}

/// The sampled probe: the probe's prompt, seeded, top-k, top-p and min-p.
const SAMPLED: u64 = 2000;

fn sampled_probe() -> eidola_engine::engine::Request {
    request(
        SAMPLED,
        probe_prompt(),
        SamplingParams::new(0.9, 8, 0.95, 0.02, 0x5eed).expect("params"),
        PROBE_TOKENS,
        CacheScope::Private,
    )
}

/// Requests sharing the probe's batch: every sampling kind, short and past the budget.
fn others(rng: &mut TestRng, n: u64) -> Vec<eidola_engine::engine::Request> {
    (0..n)
        .map(|id| {
            let len =
                if id % 2 == 0 { 3 } else { 40 } + usize::try_from(rng.below(12)).expect("small");
            request(
                id,
                rng.tokens(len, VOCAB),
                params(id),
                4 + u32::try_from(rng.below(10)).expect("small"),
                CacheScope::Private,
            )
        })
        .collect()
}

/// The probe's tokens alone, undrafted, prefilled whole: what every arrangement must
/// produce.
fn alone<D: Qwen4Device>(model: &Arc<Qwen4Model>, make: &dyn Fn() -> D) -> Vec<u32> {
    alone_with(model, make, probe(PROBE, CacheScope::Private))
}

/// `req`'s tokens alone, undrafted, prefilled whole.
fn alone_with<D: Qwen4Device>(
    model: &Arc<Qwen4Model>,
    make: &dyn Fn() -> D,
    req: eidola_engine::engine::Request,
) -> Vec<u32> {
    assert_eq!(model.config().attention.head_dim, FAST_HEAD_DIM);
    let id = req.id;
    let mut s = Solo::new(model, make(), 0, sched(256, false));
    s.submit(req);
    s.run();
    let out = s.outputs[&id].clone();
    assert_eq!(out.len(), PROBE_TOKENS as usize);
    out
}

/// Greedy and seeded sampled tokens independent of the batch, the chunking and the draft
/// width: a sampled request's drafts are kept only where they equal its ordinary samples.
pub fn batch_chunk_and_width<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let want = alone(&model, make);
    let want_sampled = alone_with(&model, make, sampled_probe());
    for k in [0u32, 1, 2, 3] {
        for chunk in [256u32, 7, 1] {
            for (others_n, late) in [(0u64, false), (4, false), (4, true)] {
                let mut s = Solo::new(&model, make(), k, sched(chunk, k > 0));
                let mut rng = TestRng(u64::from(k) * 100 + u64::from(chunk) + others_n);
                if !late {
                    s.submit(probe(PROBE, CacheScope::Private));
                    s.submit(sampled_probe());
                }
                for r in others(&mut rng, others_n) {
                    s.submit(r);
                }
                if late {
                    // The others mid-flight when the probe arrives.
                    for _ in 0..3 {
                        s.step();
                    }
                    s.submit(probe(PROBE, CacheScope::Private));
                    s.submit(sampled_probe());
                }
                s.run();
                assert_eq!(
                    s.outputs[&PROBE], want,
                    "width {k}, chunk {chunk}, {others_n} others (late {late})"
                );
                assert_eq!(
                    s.outputs[&SAMPLED], want_sampled,
                    "sampled: width {k}, chunk {chunk}, {others_n} others (late {late})"
                );
                if k > 0 {
                    assert!(s.eng.stats().drafted > 0, "width {k}: nothing drafted");
                }
            }
        }
    }
}

/// Seeded sampled requests' tokens independent of the draft width, the chunking and the
/// batch, for each regime of the sampler: top-k ranked as candidates, no top-k under
/// top-p (the serving parameters' top-k reaching past the vocabulary among them), min-p
/// alone, and plain sampling. The ids sampled from are the first three, so that drafts
/// are often accepted and a drafted sequence's tokens come from its later target rows:
/// those are its target rows' samples, each at its own position, so they are its
/// undrafted tokens.
pub fn sampled_widths_agree<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let kinds = [
        SamplingParams::new(1.3, 2, 0.95, 0.05, 11).expect("params"),
        SamplingParams::new(1.0, 0, 0.9, 0.0, 12).expect("params"),
        SamplingParams::new(1.2, 0, 1.0, 0.3, 13).expect("params"),
        SamplingParams::random(1.0, 14).expect("params"),
        SamplingParams::new(0.7, 20, 0.95, 0.0, 15).expect("params"),
    ];
    let prompt: Vec<u32> = [0, 1, 2, 1, 0, 2, 1, 2, 0].repeat(3);
    let run = |k: u32, chunk: u32, batched: bool| {
        let mut s = Solo::sampling_from(&model, make(), k, sched(chunk, k > 0), Some(3));
        for (i, p) in kinds.iter().enumerate() {
            let id = SAMPLED + i as u64;
            s.submit(request(id, prompt.clone(), *p, 16, CacheScope::Private));
            if !batched {
                s.run();
            }
        }
        s.run();
        let accepted = s.eng.stats().accepted_by_depth;
        let out: Vec<Vec<u32>> = (0..kinds.len())
            .map(|i| s.outputs[&(SAMPLED + i as u64)].clone())
            .collect();
        (out, accepted)
    };
    let (want, _) = run(0, 256, false);
    for k in [1u32, 3] {
        for (chunk, batched) in [(256u32, false), (1, true), (7, true)] {
            let (got, accepted) = run(k, chunk, batched);
            for (i, w) in want.iter().enumerate() {
                assert_eq!(
                    &got[i], w,
                    "{:?}: width {k}, chunk {chunk}, batched {batched}",
                    kinds[i]
                );
            }
            // Later target rows decided tokens.
            assert!(
                accepted[0] > 0,
                "width {k}, chunk {chunk}: no draft accepted"
            );
            if k == 3 {
                assert!(accepted[1] > 0, "chunk {chunk}: no second draft accepted");
            }
        }
    }
}

/// Every request's tokens, greedy and sampled, the same with the overlap on and off
/// (`with_overlap`): a drafted batch prefilled in chunks, the probe among requests of
/// every sampling kind.
pub fn overlap_on_and_off<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let run = |on: bool| {
        let mut outputs = None;
        with_overlap(on, || {
            let mut s = Solo::new(&model, make(), 3, sched(7, true));
            s.submit(probe(PROBE, CacheScope::Private));
            for r in others(&mut TestRng(77), 6) {
                s.submit(r);
            }
            s.run();
            assert!(s.eng.stats().drafted > 0, "nothing drafted");
            outputs = Some(s.outputs.clone());
        });
        outputs.expect("the run")
    };
    let (on, off) = (run(true), run(false));
    assert_eq!(on.len(), 7);
    assert_eq!(on, off);
}

/// Greedy tokens independent of a prefix-cache hit, and the same again after the idle
/// scrub cleared the scratch.
pub fn hits_and_scrubs<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let want = alone(&model, make);
    for k in [0u32, 3] {
        let mut s = Solo::new(&model, make(), k, sched(256, k > 0));
        // A request sharing the probe's first 40 positions, in the probe's cache scope.
        let mut prefix = probe_prompt();
        prefix.truncate(40);
        prefix.push(7);
        s.submit(request(1, prefix, SamplingParams::greedy(), 3, keyed(9)));
        s.run();
        let hits = s.eng.stats().prefix_hit_tokens;
        s.submit(probe(PROBE, keyed(9)));
        s.run();
        assert!(
            s.eng.stats().prefix_hit_tokens >= hits + 32,
            "width {k}: the probe missed the cache"
        );
        assert_eq!(s.outputs[&PROBE], want, "width {k}: after a cache hit");
        // Idle steps scrub the scratch; the probe again, cold, in a fresh scope.
        s.step();
        assert!(
            s.eng.executor().idle_scrubs() >= 1,
            "width {k}: no idle scrub"
        );
        assert!(
            s.eng.executor().scratch_is_zero(),
            "width {k}: the scrub left data"
        );
        s.submit(probe(PROBE + 1, keyed(10)));
        s.run();
        assert_eq!(s.outputs[&(PROBE + 1)], want, "width {k}: after a scrub");
    }
}

/// The widened fixture's requests (past the budget, drafted and not, in chunks) on a
/// device computing the reference's values, against the reference executor: the
/// widening is a model both executors run, and the fast plans at its width are right.
pub fn widened_matches_the_reference<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    for (k, chunk) in [(0u32, 256u32), (3, 7)] {
        let g = Geometry::plain(k);
        let mut h = Harness::with_model(
            model.clone(),
            make(),
            cpu_config(&g),
            cuda_config_for(&g, &model),
            sched(chunk, k > 0),
        );
        let mut rng = TestRng(77 + u64::from(k));
        for r in others(&mut rng, 3) {
            h.submit(r);
        }
        h.submit(probe(PROBE, CacheScope::Private));
        h.run();
        h.flush();
        assert!(h.pair().compared_logits >= u64::from(PROBE_TOKENS));
    }
}

/// Prompt tokens that name a request: no wider than the smallest chunk.
const KEY_TOKENS: usize = 6;

/// The fast executor under the engine, every target logits row it produces kept by its
/// request (its first [`KEY_TOKENS`] prompt tokens, from its row at position 0) and
/// position.
struct Rows<D: Qwen4Device> {
    inner: Qwen4CudaExecutor<D>,
    /// Each slot's request, from its row at position 0.
    owner: HashMap<u32, Vec<u32>>,
    /// Per request and position, the logits row's bits.
    rows: BTreeMap<(Vec<u32>, u32), Vec<u32>>,
    /// The most query tokens one step carried.
    widest: u32,
}

impl<D: Qwen4Device> Executor for Rows<D> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        let mut s = step.clone();
        s.return_logits = true;
        let mut out = self.inner.execute(&s)?;
        self.widest = self.widest.max(step.query_tokens());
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
            let owner = self.owner[&e.slot].clone();
            let last = e.context_len + e.num_tokens - 1;
            for (j, row) in (0u32..).zip(&rows) {
                let bits: Vec<u32> = row.iter().map(|v| v.to_bits()).collect();
                let at = (owner.clone(), last + j);
                if let Some(seen) = self.rows.insert(at.clone(), bits.clone()) {
                    assert_eq!(seen, bits, "position {} logits computed twice apart", at.1);
                }
            }
        }
        if !step.return_logits {
            out.logits = None;
        }
        Ok(out)
    }
}

/// Every request's logits, position by position, bit for bit the same whatever the step's
/// token budget and prefill chunk: steps of a few rows in chunks of 7, and steps of up to
/// 4,096 rows prefilling whole prompts side by side in pieces of 512; undrafted among
/// requests of every sampling kind, and drafted among greedy ones.
pub fn wide_steps<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    for k in [0u32, 3] {
        let run = |budget: u32, chunk: u32| {
            let g = Geometry {
                blocks: 2048,
                ..Geometry::plain(k)
            };
            let mut cfg = cuda_config_for(&g, &model);
            cfg.record = false;
            cfg.buckets.push(Bucket {
                max_seqs: 32,
                max_tokens: 4096,
            });
            let mut inner = Qwen4CudaExecutor::new(make(), &model, cfg).expect("the executor");
            on_thread_path(&mut inner);
            let ex = Rows {
                inner,
                owner: HashMap::new(),
                rows: BTreeMap::new(),
                widest: 0,
            };
            let sched = SchedulerConfig {
                max_batched_tokens: budget,
                max_prefill_chunk: chunk,
                ..sched(chunk, k > 0)
            };
            let mut eng = Engine::new(ex, sched).expect("a valid configuration");
            let mut rng = TestRng(611 + u64::from(k));
            for id in 0..14u64 {
                let len = 150 + usize::try_from(rng.below(320)).expect("small");
                let out = 6 + u32::try_from(rng.below(10)).expect("small");
                // Drafted, greedy only: a sampled token drawn through speculative acceptance
                // follows its draft's distribution, so where a request's drafting starts
                // (its last prompt token alone in a row drafts) picks among equally
                // distributed tokens.
                let sampling = if k == 0 {
                    params(id)
                } else {
                    SamplingParams::greedy()
                };
                let r = request(
                    id,
                    rng.tokens(len, VOCAB),
                    sampling,
                    out,
                    CacheScope::Private,
                );
                eng.submit(r).expect("submit");
            }
            let mut now = 0;
            while eng.unfinished() > 0 {
                eng.step(now).expect("step");
                scan(eng.kv(), &eng.executor().inner);
                now += 1;
                assert!(now < 100_000, "no progress");
            }
            eng.flush().expect("flush");
            assert_eq!(eng.stats().preemptions, 0, "a preemption re-keys a slot");
            if k > 0 {
                assert!(eng.stats().drafted > 0, "width {k}: nothing drafted");
            }
            let ex = eng.executor();
            (ex.rows.clone(), ex.widest)
        };
        let (narrow, small) = run(256, 7);
        let (wide, large) = run(4096, 512);
        assert!(
            small <= 256 && large > 2048,
            "steps of {small} and {large} rows"
        );
        assert!(narrow.len() >= 14 * 6, "{} logits rows", narrow.len());
        assert_eq!(
            narrow.keys().collect::<Vec<_>>(),
            wide.keys().collect::<Vec<_>>(),
            "width {k}: the positions with logits"
        );
        for (at, bits) in &narrow {
            assert!(
                wide[at] == *bits,
                "width {k}: position {} of a request differs between 256-token steps in \
                 chunks of 7 and 4,096-token steps in pieces of 512",
                at.1
            );
        }
    }
}
