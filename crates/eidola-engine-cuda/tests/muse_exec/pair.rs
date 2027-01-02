//! The CUDA executor beside the CPU reference executor, driven by the real engine: every
//! step goes to both, and must agree in its tokens, in every produced token's logits bit
//! for bit, in every draft, and in which blocks are encrypted. After every step the memory scan runs on
//! the device executor: free blocks zero, free slots empty, the host tier holding only
//! ciphertext.
#![allow(dead_code)]

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use eidola_engine::engine::{CacheScope, Engine, Request, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::{BootKey, CacheKey, Lineage, SaltDeriver};
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cpu::muse::{MuseCpuExecutor, MuseCpuExecutorConfig};
use eidola_engine_cuda::muse::{MuseCudaExecutor, MuseCudaExecutorConfig, MuseDevice};
use eidola_engine_model::muse::{MuseDrafter, MuseModel, load_drafter, load_reference};

use super::Path;

/// Ids prompts are drawn from: every id below the vision placeholders.
pub const VOCAB: u32 = 500;
/// The fixture's image placeholder.
pub const IMAGE: u32 = 500;
/// The ids the executors may emit.
pub const SAMPLEABLE: u32 = 509;

pub fn fixture_dir() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-model/tests/fixtures/muse_tiny_d128")
}

/// The model crate's synthetic fixture with the released head width.
pub fn fixture() -> Arc<MuseModel> {
    static MODEL: OnceLock<Arc<MuseModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| Arc::new(load_reference(&fixture_dir()).expect("the fixture")))
        .clone()
}

/// The fixture's drafter, whose blocks are the released 16 rows.
pub fn drafter() -> Arc<MuseDrafter> {
    static DRAFTER: OnceLock<Arc<MuseDrafter>> = OnceLock::new();
    DRAFTER
        .get_or_init(|| {
            let dir = fixture_dir().join("drafter");
            Arc::new(load_drafter(&dir, &fixture()).expect("the fixture's drafter"))
        })
        .clone()
}

/// Deterministic test RNG (SplitMix64).
pub struct TestRng(pub u64);

impl TestRng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        eidola_engine::sampling::mix64(self.0)
    }
    /// Uniform below `n`.
    pub fn below(&mut self, n: u32) -> u32 {
        u32::try_from(self.next() % u64::from(n)).expect("below a u32")
    }
    pub fn tokens(&mut self, n: u32, vocab: u32) -> Vec<u32> {
        (0..n).map(|_| self.below(vocab)).collect()
    }
}

/// Blocks of 4 positions, 32 slots, sequences to 1,024 positions, `k` drafts a step,
/// graphs off.
pub fn config(blocks: u32, window_blocks: u32, k: u32) -> MuseCudaExecutorConfig {
    let bucket = |max_seqs, max_tokens| Bucket {
        max_seqs,
        max_tokens,
    };
    MuseCudaExecutorConfig {
        block_size: 4,
        num_blocks: blocks,
        window_blocks,
        host_blocks: 0,
        window_host_blocks: 0,
        num_state_slots: 32,
        max_model_len: 1024,
        buckets: vec![bucket(1, 16), bucket(8, 64), bucket(32, 256)],
        draft_tokens: k,
        draft_steps: None,
        sampleable_vocab_size: SAMPLEABLE,
        window_split: None,
        decode_launch: None,
        graphs: super::EAGER.graphs,
    }
}

pub fn cpu_config(c: &MuseCudaExecutorConfig) -> MuseCpuExecutorConfig {
    MuseCpuExecutorConfig {
        block_size: c.block_size,
        num_blocks: c.num_blocks,
        window_blocks: c.window_blocks,
        host_blocks: c.host_blocks,
        window_host_blocks: c.window_host_blocks,
        num_state_slots: c.num_state_slots,
        max_model_len: c.max_model_len,
        buckets: c.buckets.clone(),
        draft_tokens: c.draft_tokens,
        draft_steps: c.draft_steps.clone(),
        sampleable_vocab_size: c.sampleable_vocab_size,
        // The drafts it made, to compare.
        record: c.draft_tokens > 0,
    }
}

/// An executor on `dev` whose decode steps run by `path`.
pub fn executor<D: MuseDevice>(
    dev: D,
    mut cfg: MuseCudaExecutorConfig,
    path: Path,
) -> MuseCudaExecutor<D> {
    cfg.graphs = path.graphs;
    cfg.window_split = path.window_split;
    cfg.decode_launch = path.decode_launch;
    let mut ex =
        MuseCudaExecutor::new(dev, &fixture(), Some(&drafter()), cfg).expect("the executor");
    ex.set_decode_path(path.decode).expect("the decode path");
    ex
}

pub fn sched(chunk: u32, speculative: bool) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: 256,
        max_seqs: 32,
        max_prefill_chunk: chunk,
        eos_token_ids: Vec::new(),
        speculative,
        cache: CachePolicy::default(),
        sweep_interval_ms: 1000,
    }
}

pub fn keyed(n: u32) -> CacheScope {
    let n = u8::try_from(n).expect("a small key");
    let salt: Lineage = SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32]))
        .lineage(&CacheKey::from_bytes([n; 32]));
    CacheScope::Keyed(salt)
}

pub fn request(
    id: u32,
    prompt: Vec<u32>,
    sampling: SamplingParams,
    max_tokens: u32,
    cache: CacheScope,
) -> Request {
    Request {
        id: id.into(),
        prompt,
        sampling,
        max_tokens,
        required_cached_tokens: 0,
        generated_spans: Vec::new(),
        resumed_prompt_tokens: 0,
        stop_token_ids: Vec::new(),
        cache,
    }
}

/// Greedy, sampled plainly, and sampled under every limit, by turns.
pub fn params(i: u32) -> SamplingParams {
    let seed = u64::from(i);
    match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 1000 + seed).expect("params"),
        _ => SamplingParams::new(0.7, 8, 0.9, 0.05, 2000 + seed).expect("params"),
    }
}

pub fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Both executors, step for step.
pub struct Pair<D: MuseDevice> {
    pub cpu: MuseCpuExecutor,
    pub cuda: MuseCudaExecutor<D>,
    pub compared_logits: u64,
    pub compared_drafts: u64,
    /// Drafting rows by the drafts they kept.
    pub kept: [u64; 16],
    steps: u64,
}

impl<D: MuseDevice> Executor for Pair<D> {
    fn spec(&self) -> &ModelSpec {
        self.cpu.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        let n = self.steps;
        let mut s = step.clone();
        s.return_logits = true;
        let a = self.cpu.execute(&s)?;
        let b = self.cuda.execute(&s)?;
        let records = self.cpu.take_records();
        let drafted = records.iter().filter(|r| !r.drafts.is_empty());
        let drafted: Vec<_> = drafted.map(|r| r.drafts.clone()).collect();
        assert_eq!(drafted, self.cuda.take_drafts(), "step {n}: drafts");
        self.compared_drafts += drafted.len() as u64;
        for (e, &m) in step.seqs.iter().zip(&a.num_tokens) {
            if e.sample && e.num_drafts > 0 {
                self.kept[m as usize - 1] += 1;
            }
        }
        assert_eq!(a.num_tokens, b.num_tokens, "step {n}: token counts");
        assert_eq!(a.tokens, b.tokens, "step {n}: tokens");
        let rows = |o: &StepOutput| o.logits.clone().expect("logits");
        for (r, (x, y)) in rows(&a).iter().zip(&rows(&b)).enumerate() {
            assert_eq!(x.len(), y.len(), "step {n} row {r}: logits rows");
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                assert!(bits(u) == bits(v), "step {n} row {r}: logits of token {j}");
                self.compared_logits += 1;
            }
        }
        for (g, group) in (0..).zip(&self.cpu.spec().kv_groups) {
            for b in 1..group.num_blocks {
                assert_eq!(
                    self.cpu.block_is_encrypted(g, b),
                    self.cuda.block_is_encrypted(g, b),
                    "step {n}: group {g} block {b} encryption"
                );
            }
        }
        let mut out = b;
        if !step.return_logits {
            out.logits = None;
        }
        Ok(out)
    }
}

pub struct Harness<D: MuseDevice> {
    pub eng: Engine<Pair<D>>,
    pub now: u64,
    pub outputs: HashMap<u32, Vec<u32>>,
    /// Prompt positions each finished request was served from the cache.
    pub cached: HashMap<u32, u32>,
}

impl<D: MuseDevice> Harness<D> {
    /// Over `cfg`, prefilling in chunks of at most `chunk`.
    pub fn new(dev: D, cfg: MuseCudaExecutorConfig, path: Path, chunk: u32) -> Self {
        let sched = sched(chunk, cfg.draft_tokens > 0);
        let cpu = MuseCpuExecutor::new(fixture(), Some(drafter()), cpu_config(&cfg));
        let mut cuda = executor(dev, cfg, path);
        cuda.record_drafts();
        assert_eq!(cpu.spec(), cuda.spec(), "both give the engine one spec");
        let pair = Pair {
            cpu,
            cuda,
            compared_logits: 0,
            compared_drafts: 0,
            kept: [0; 16],
            steps: 0,
        };
        Harness {
            eng: Engine::new(pair, sched).expect("a valid configuration"),
            now: 0,
            outputs: HashMap::new(),
            cached: HashMap::new(),
        }
    }

    pub fn submit(&mut self, req: Request) {
        let id = u32::try_from(req.id).expect("a small id");
        self.outputs.insert(id, Vec::new());
        self.eng.submit(req).expect("submit");
    }

    /// The memory scan, on the device executor.
    pub fn check(&self) {
        let (kv, ex) = (self.eng.kv(), &self.eng.executor().cuda);
        kv.check_invariants();
        let pending = kv.pending_zeros();
        for (g, b) in kv.free_block_set() {
            if !pending.contains(&(g, b)) {
                assert!(ex.block_is_zero(g, b), "free block {g}/{b} holds data");
            }
        }
        let resets = kv.pending_slot_resets();
        for slot in kv.free_slot_set() {
            if !resets.contains(&slot) {
                assert!(ex.slot_state_is_zero(slot), "free slot {slot} maps blocks");
            }
        }
        let host_zeros = kv.pending_host_zeros();
        for (g, b) in kv.free_host_set() {
            if !host_zeros.contains(&(g, b)) {
                assert!(ex.host_block_is_zero(g, b), "free host block {g}/{b}");
            }
        }
        let demoting: BTreeSet<(u32, u32)> = (kv.pending_transfers().iter())
            .filter(|t| t.3)
            .map(|t| (t.0, t.2))
            .collect();
        for (g, b) in kv.host_cache_blocks() {
            if !demoting.contains(&(g, b)) {
                assert!(
                    ex.host_block_is_encrypted(g, b),
                    "held host block {g}/{b} holds no ciphertext"
                );
            }
        }
    }

    pub fn step(&mut self) {
        for e in self.eng.step(self.now).expect("step") {
            let id = u32::try_from(e.id).expect("a small id");
            self.outputs.entry(id).or_default().extend(&e.tokens);
            if e.finish.is_some() {
                self.cached.insert(id, e.cached_prompt_tokens);
            }
        }
        self.now += 1;
        self.check();
    }

    pub fn run(&mut self) {
        let end = self.now + 100_000;
        while self.eng.unfinished() > 0 {
            self.step();
            assert!(self.now < end, "no progress");
        }
        self.eng.flush().expect("flush");
        self.check();
    }

    pub fn run_one(&mut self, req: Request) -> Vec<u32> {
        let id = u32::try_from(req.id).expect("a small id");
        self.submit(req);
        self.run();
        self.outputs[&id].clone()
    }

    pub fn pair(&self) -> &Pair<D> {
        self.eng.executor()
    }
}
