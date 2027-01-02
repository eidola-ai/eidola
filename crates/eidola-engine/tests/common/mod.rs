//! Shared harness for the simulation tests.

#![allow(dead_code)]

use std::collections::HashMap;

use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::kv::CachePolicy;
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec, reference_generate};
use eidola_engine::sampling::{SamplingParams, mix64};
use eidola_engine::secret::{BootKey, CacheKey, Lineage, SaltDeriver};
use eidola_engine::spec::ModelSpec;

/// Deterministic test RNG (SplitMix64).
pub struct TestRng(pub u64);

impl TestRng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
    pub fn var_tokens(&mut self, min: usize, extra: u64, vocab: u32) -> Vec<u32> {
        let n = min + self.below(extra) as usize;
        self.tokens(n, vocab)
    }
    pub fn tokens(&mut self, n: usize, vocab: u32) -> Vec<u32> {
        (0..n).map(|_| self.below(vocab as u64) as u32).collect()
    }
}

/// The lineage of client key `[n; 32]` under a fixed boot key.
pub fn salt(n: u8) -> Lineage {
    SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32])).lineage(&CacheKey::from_bytes([n; 32]))
}

pub struct Harness {
    pub eng: Engine<MockExecutor>,
    pub spec: ModelSpec,
    pub cfg: MockConfig,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
    pub finished: HashMap<u64, FinishReason>,
    pub cached: HashMap<u64, u32>,
    pub eos: Vec<u32>,
    /// Run the full invariant scan after every step.
    pub checks: bool,
}

impl Harness {
    pub fn new(spec: ModelSpec, sched: SchedulerConfig, cfg: MockConfig) -> Self {
        let eos = sched.eos_token_ids.clone();
        Self {
            eng: Engine::new(MockExecutor::new(spec.clone(), cfg), sched)
                .expect("valid configuration"),
            spec,
            cfg,
            now: 0,
            outputs: HashMap::new(),
            finished: HashMap::new(),
            cached: HashMap::new(),
            eos,
            checks: true,
        }
    }

    /// A harness whose mock declares chunk grid `grid`.
    pub fn with_grid(spec: ModelSpec, sched: SchedulerConfig, cfg: MockConfig, grid: u32) -> Self {
        let eos = sched.eos_token_ids.clone();
        Self {
            eng: Engine::new(
                MockExecutor::new(spec.clone(), cfg).with_chunk_grid(grid),
                sched,
            )
            .expect("valid configuration"),
            spec,
            cfg,
            now: 0,
            outputs: HashMap::new(),
            finished: HashMap::new(),
            cached: HashMap::new(),
            eos,
            checks: true,
        }
    }

    pub fn submit(&mut self, req: Request) {
        self.outputs.insert(req.id, Vec::new());
        self.eng.submit(req).expect("submit");
    }

    pub fn check(&self) {
        if self.checks {
            self.check_now();
        }
    }

    /// The full invariant scan, whatever `checks` says.
    pub fn check_now(&self) {
        let kv = self.eng.kv();
        kv.check_invariants();
        kv.check_no_reservations();
        // A claim on a snapshot is a waiting request's: none outlives the queue.
        if self.eng.waiting() == 0 {
            assert_eq!(kv.outstanding_claims(), 0, "a claim outlived its request");
        }
        let pending = kv.pending_zeros();
        for (g, b) in kv.free_block_set() {
            if !pending.contains(&(g, b)) {
                assert!(
                    self.eng.executor().block_is_zero(g, b),
                    "free block {g}/{b} holds data with no zero pending"
                );
            }
        }
        // Idle blocks are ciphertext on the executor and mapped ones plaintext, once the
        // queued encryptions and decryptions have run.
        let idle = kv.idle_blocks();
        let crypts = kv.pending_crypts();
        let transfers = kv.pending_transfers();
        let landing: std::collections::BTreeSet<(u32, u32)> = transfers
            .iter()
            .filter(|t| !t.3)
            .map(|t| (t.0, t.1))
            .collect();
        let demoting: std::collections::BTreeSet<(u32, u32)> = transfers
            .iter()
            .filter(|t| t.3)
            .map(|t| (t.0, t.2))
            .collect();
        // The host tier: free host blocks are zero or have a zero queued, and every held
        // one holds ciphertext (once a queued demotion into it has run).
        let host_zeros = kv.pending_host_zeros();
        for (g, hb) in kv.free_host_set() {
            if !host_zeros.contains(&(g, hb)) {
                assert!(
                    self.eng.executor().host_block_is_zero(g, hb),
                    "free host block {g}/{hb} holds data with no zero pending"
                );
            }
        }
        for (g, hb) in kv.host_cache_blocks() {
            if !demoting.contains(&(g, hb)) {
                assert!(
                    self.eng.executor().host_encrypted_under(g, hb).is_some(),
                    "held host block {g}/{hb} holds no ciphertext"
                );
            }
        }
        for (g, b) in kv.cache_blocks().union(&kv.sequence_blocks()) {
            if landing.contains(&(*g, *b)) {
                continue;
            }
            let want = idle.contains(&(*g, *b));
            // A queued zero runs before the step's crypts: a block reused with one
            // queued (a reclaimed snapshot's buffer taking a state saved at release)
            // is plaintext by then, whatever it held.
            let device =
                self.eng.executor().block_is_encrypted(*g, *b) && !pending.contains(&(*g, *b));
            match crypts.get(&(*g, *b)) {
                Some(&encrypt) => assert!(
                    encrypt == want && device != want,
                    "block {g}/{b}: queued crypt disagrees with its state"
                ),
                None => assert_eq!(
                    device,
                    want,
                    "block {g}/{b}: {} on the executor while {}",
                    if device { "encrypted" } else { "plaintext" },
                    if want { "idle" } else { "mapped" }
                ),
            }
        }
    }

    /// Runs pending maintenance (as a caller does when the last request ends) and checks.
    pub fn flush(&mut self) {
        self.eng.flush().expect("flush");
        self.check();
    }

    pub fn step(&mut self) {
        let events = self.eng.step(self.now).expect("step");
        for e in events {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
            if let Some(f) = e.finish {
                assert!(self.finished.insert(e.id, f).is_none(), "finished twice");
                self.cached.insert(e.id, e.cached_prompt_tokens);
            }
        }
        self.check();
    }

    pub fn run(&mut self) {
        let mut guard = 0;
        while self.eng.unfinished() > 0 {
            self.step();
            self.now += 1;
            guard += 1;
            assert!(guard < 1_000_000, "no progress");
        }
    }

    pub fn expected(
        &self,
        prompt: &[u32],
        params: &SamplingParams,
        max_tokens: u32,
        stop: &[u32],
    ) -> Vec<u32> {
        let mut all_stop = stop.to_vec();
        all_stop.extend(&self.eos);
        reference_generate(&self.spec, &self.cfg, prompt, params, max_tokens, &all_stop)
    }
}

pub fn request(
    id: u64,
    prompt: Vec<u32>,
    params: SamplingParams,
    max_tokens: u32,
    cache: CacheScope,
) -> Request {
    Request {
        id,
        prompt,
        sampling: params,
        max_tokens,
        required_cached_tokens: 0,
        generated_spans: Vec::new(),
        resumed_prompt_tokens: 0,
        stop_token_ids: Vec::new(),
        cache,
    }
}

pub fn sched(speculative: bool) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: 256,
        max_seqs: 32,
        max_prefill_chunk: 256,
        eos_token_ids: Vec::new(),
        speculative,
        cache: CachePolicy::default(),
        sweep_interval_ms: 1000,
    }
}

/// vocab 32, block 4, SWA window 6, drafter window 10, `blocks` per group, 32 slots, k = 3.
pub fn small_spec(blocks: u32) -> ModelSpec {
    mimo_like_spec(
        Geometry::default().num_blocks(blocks).slots(32).drafts(3),
        6,
        10,
    )
}
