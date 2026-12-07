//! The Qwen4 executor's fast profile alone through the real engine, over the fixture
//! widened to the fast attention's head width ([`fixture_d256`]): one greedy request's
//! tokens are the same whatever shares its batch, however its prompt is chunked, with a
//! prefix-cache hit or without, at every draft width, and after an idle scrub; the memory
//! scan holds after every step. Generic over the device: the planning host device
//! (`tests/qwen4_host.rs`) and a GPU (`tests/qwen4_fast.rs`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use eidola_engine::engine::{CacheScope, Engine, SchedulerConfig};
use eidola_engine::sampling::SamplingParams;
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
        let mut cfg = cuda_config_for(&Geometry::plain(k), model);
        cfg.record = false;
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
    assert_eq!(model.config().attention.head_dim, FAST_HEAD_DIM);
    let mut s = Solo::new(model, make(), 0, sched(256, false));
    s.submit(probe(PROBE, CacheScope::Private));
    s.run();
    let out = s.outputs[&PROBE].clone();
    assert_eq!(out.len(), PROBE_TOKENS as usize);
    out
}

/// Greedy tokens independent of the batch, the chunking and the draft width.
pub fn batch_chunk_and_width<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let want = alone(&model, make);
    for k in [0u32, 1, 2, 3] {
        for chunk in [256u32, 7, 1] {
            for (others_n, late) in [(0u64, false), (4, false), (4, true)] {
                let mut s = Solo::new(&model, make(), k, sched(chunk, k > 0));
                let mut rng = TestRng(u64::from(k) * 100 + u64::from(chunk) + others_n);
                if !late {
                    s.submit(probe(PROBE, CacheScope::Private));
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
                }
                s.run();
                assert_eq!(
                    s.outputs[&PROBE], want,
                    "width {k}, chunk {chunk}, {others_n} others (late {late})"
                );
                if k > 0 {
                    assert!(s.eng.stats().drafted > 0, "width {k}: nothing drafted");
                }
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
