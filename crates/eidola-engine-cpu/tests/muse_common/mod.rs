//! Shared harness: the serving core's engine over the Muse CPU executor on the model
//! crate's committed synthetic fixtures (six layers, two of them global, a 16-position
//! window; NVFP4 and BF16), drafting or not, with every row and every drafted block checked
//! against the dense oracle and the memory checked after every step.

#![allow(dead_code)]

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::{SamplingParams, Stream, det_exp, mix64, uniform};
use eidola_engine::secret::{BootKey, CacheKey, Lineage, SaltDeriver};
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cpu::muse::{
    MuseCpuExecutor, MuseCpuExecutorConfig, MuseDenseOracle, MuseDenseRun, ReplaceDrafts, RowRecord,
};
use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{
    DraftBlock, MuseConfig, MuseDrafter, MuseModel, load_drafter, model_of,
};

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

/// Raises the soft memory-lock limit to the hard one, so the host tier's locked pools
/// fit; never lowers it.
pub fn allow_memlock() {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
    let l = getrlimit(Resource::Memlock);
    if l.current.is_some() && l.current != l.maximum {
        let _ = setrlimit(
            Resource::Memlock,
            Rlimit {
                current: l.maximum,
                maximum: l.maximum,
            },
        );
    }
}

/// Serializes the tests of one binary that build executors with a host tier.
pub fn memlock_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    allow_memlock();
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The lineage of client key `[n; 32]` under a fixed boot key.
pub fn salt(n: u8) -> Lineage {
    SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32])).lineage(&CacheKey::from_bytes([n; 32]))
}

/// Token ids prompts are drawn from: every id below the vision placeholders.
pub const VOCAB: u32 = 500;
/// The fixtures' image placeholder.
pub const IMAGE: u32 = 500;
/// Token ids the executor may emit: the fixtures' whole vocabulary.
pub const SAMPLEABLE: u32 = 512;
/// The global group, the sliding one and, when drafting, the drafter's.
pub const GLOBAL: u32 = 0;
pub const SLIDING: u32 = 1;
pub const DRAFTER: u32 = 2;

pub fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-model/tests/fixtures")
        .join(name)
}

/// The fixture `name`, its configuration passed through `configure`.
pub fn load(name: &str, configure: impl FnOnce(MuseConfig) -> MuseConfig) -> Arc<MuseModel> {
    let store = Arc::new(WeightSet::open_dir(&fixture_dir(name)).unwrap());
    Arc::new(model_of(store, |c| Ok(configure(c))).unwrap())
}

pub const FIXTURES: [&str; 2] = ["muse_tiny", "muse_tiny_bf16"];

/// Both fixtures, NVFP4 first.
pub fn fixtures() -> [Arc<MuseModel>; 2] {
    static MODELS: OnceLock<[Arc<MuseModel>; 2]> = OnceLock::new();
    MODELS
        .get_or_init(|| FIXTURES.map(|name| load(name, |c| c)))
        .clone()
}

/// The fixture `name`'s drafter for `model`, with blocks of `block` rows: no tensor's shape
/// depends on the block, whose rows are 8 in the fixture.
pub fn load_block_drafter(name: &str, model: &MuseModel, block: usize) -> Arc<MuseDrafter> {
    let mut d = load_drafter(&fixture_dir(name).join("drafter"), model).unwrap();
    d.weights.config.block_size = block;
    Arc::new(d)
}

/// A model and how it drafts: its drafter, and the drafts a step.
#[derive(Clone)]
pub struct Rig {
    pub model: Arc<MuseModel>,
    pub drafter: Option<Arc<MuseDrafter>>,
    pub drafts: u32,
}

impl Rig {
    /// A harness of this rig, its drafts taking the place of the two configurations'.
    pub fn harness(&self, cfg: MuseCpuExecutorConfig, sched: SchedulerConfig) -> Harness {
        self.replacing(cfg, sched, None)
    }

    /// The same, verifying what `replace` returns in place of the drafter's drafts.
    pub fn replacing(
        &self,
        mut cfg: MuseCpuExecutorConfig,
        mut sched: SchedulerConfig,
        replace: Option<ReplaceDrafts>,
    ) -> Harness {
        cfg.draft_tokens = self.drafts;
        sched.speculative = self.drafts > 0;
        Harness::new(self, cfg, sched, replace)
    }

    /// The KV groups.
    pub fn groups(&self) -> std::ops::Range<u32> {
        0..2 + u32::from(self.drafts > 0)
    }
}

/// `model`, without drafting.
pub fn undrafted(model: Arc<MuseModel>) -> Rig {
    Rig {
        model,
        drafter: None,
        drafts: 0,
    }
}

/// Both fixtures drafting `widths` from blocks of `block` rows.
pub fn drafting(block: usize, widths: &[u32]) -> Vec<Rig> {
    let mut rigs = Vec::new();
    for (name, model) in FIXTURES.into_iter().zip(fixtures()) {
        let drafter = load_block_drafter(name, &model, block);
        rigs.extend(widths.iter().map(|&drafts| Rig {
            model: model.clone(),
            drafter: Some(drafter.clone()),
            drafts,
        }));
    }
    rigs
}

thread_local! {
    static EVERY_WIDTH: Cell<bool> = const { Cell::new(false) };
}

/// Both fixtures undrafted, at two widths of their own block of 8 rows, its widest among
/// them, and at 15 from a block of the released 16; inside [`at_every_width`], at every
/// width of the block of 8.
pub fn rigs() -> Vec<Rig> {
    let mut rigs = if EVERY_WIDTH.get() {
        drafting(8, &[0, 1, 2, 3, 4, 5, 6, 7])
    } else {
        drafting(8, &[0, 3, 7])
    };
    rigs.extend(drafting(16, &[15]));
    rigs
}

/// Tests by name, for [`at_every_width`].
#[allow(unused_macros)]
macro_rules! tests {
    ($($test:ident),* $(,)?) => {
        &[$((stringify!($test), $test as fn())),*]
    };
}
#[allow(unused_imports)]
pub(crate) use tests;

/// Runs each test with [`rigs`] at every width, all of them before any failure is reported.
pub fn at_every_width(tests: &[(&str, fn())]) {
    let failed: Vec<&str> = std::thread::scope(|s| {
        let run = |test: fn()| {
            move || {
                EVERY_WIDTH.set(true);
                test();
            }
        };
        let running: Vec<_> = (tests.iter())
            .map(|&(name, test)| (name, s.spawn(run(test))))
            .collect();
        (running.into_iter())
            .filter_map(|(name, t)| t.join().is_err().then_some(name))
            .collect()
    });
    assert!(failed.is_empty(), "{failed:?}");
}

/// What a request with `p` chooses from, worked out from the definition: each id's
/// probability, those it never chooses left out.
pub fn expected_probs(ids: &[u32], scores: &[f32], p: &SamplingParams) -> BTreeMap<u32, f64> {
    let t = f64::from(p.temperature());
    let z: BTreeMap<u32, f64> = (ids.iter().zip(scores))
        .map(|(&id, &s)| (id, f64::from(s) / t))
        .collect();
    let max = z.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: BTreeMap<u32, f64> = z.iter().map(|(&id, z)| (id, det_exp(z - max))).collect();
    let total: f64 = e.values().sum();
    let mut q: BTreeMap<u32, f64> = e.iter().map(|(&id, e)| (id, e / total)).collect();
    if p.top_k() == 0 && p.top_p() == 1.0 && p.min_p() == 0.0 {
        return q;
    }
    // Best first; a stable sort of ids in order leaves the lower of a tie first.
    let mut rank: Vec<u32> = q.keys().copied().collect();
    rank.sort_by(|a, b| q[b].total_cmp(&q[a]));
    if p.top_k() > 0 {
        rank.truncate(p.top_k() as usize);
    }
    let mass = |kept: &[u32]| -> f64 {
        (q.iter().filter(|(id, _)| kept.contains(id)))
            .map(|(_, q)| q)
            .sum()
    };
    let enough = f64::from(p.top_p()) * mass(&rank);
    let n = (1..=rank.len()).find(|&n| mass(&rank[..n]) >= enough);
    rank.truncate(n.unwrap());
    let floor = f64::from(p.min_p()) * q[&rank[0]];
    rank.retain(|id| q[id] >= floor);
    let kept = mass(&rank);
    q.retain(|id, _| rank.contains(id));
    q.values_mut().for_each(|q| *q /= kept);
    q
}

/// The path a request with `p` takes through `block` from position `first`, worked out from
/// the definition and by none of the code the executor runs for it.
pub fn expected_path(block: &DraftBlock, p: &SamplingParams, first: u64) -> Vec<u32> {
    let (mut path, mut before) = (Vec::new(), 0);
    for (i, ids) in block.candidates.iter().enumerate() {
        let scores = block.scores[i].row(before);
        if p.is_greedy() {
            let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            before = scores.iter().position(|&s| s == best).unwrap();
            path.push(ids[before]);
            continue;
        }
        let q = expected_probs(ids, scores, p);
        let u = uniform(p.seed(), first + i as u64, Stream::Sample) * q.values().sum::<f64>();
        // `u` is under the whole sum, and this is that sum in the same order.
        let mut sum = 0.0;
        let chosen = q.iter().find(|(_, q)| {
            sum += **q;
            sum > u
        });
        let id = *chosen.unwrap().0;
        before = ids.iter().position(|&c| c == id).unwrap();
        path.push(id);
    }
    path
}

/// Blocks of 4, `blocks` global and `window_blocks` sliding ones (and as many for a
/// drafter), 32 slots.
pub fn exec_config(blocks: u32, window_blocks: u32) -> MuseCpuExecutorConfig {
    let bucket = |max_seqs, max_tokens| Bucket {
        max_seqs,
        max_tokens,
    };
    MuseCpuExecutorConfig {
        block_size: 4,
        num_blocks: blocks,
        window_blocks,
        host_blocks: 0,
        window_host_blocks: 0,
        num_state_slots: 32,
        max_model_len: 1024,
        buckets: vec![bucket(1, 16), bucket(8, 64), bucket(32, 256)],
        draft_tokens: 0,
        draft_steps: None,
        sampleable_vocab_size: SAMPLEABLE,
        record: true,
    }
}

/// Prefill in chunks of at most `chunk`.
pub fn chunked(chunk: u32) -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: 256,
        max_seqs: 32,
        max_prefill_chunk: chunk,
        eos_token_ids: Vec::new(),
        speculative: false,
        cache: CachePolicy::default(),
        sweep_interval_ms: 1000,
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
        resumed_prompt_tokens: 0,
        generated_spans: Vec::new(),
        stop_token_ids: Vec::new(),
        cache,
    }
}

pub fn keyed(n: u8) -> CacheScope {
    CacheScope::Keyed(salt(n))
}

pub fn params(i: u64) -> SamplingParams {
    match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 1000 + i).unwrap(),
        // A top-k that also cuts the fixtures' four candidates.
        _ => SamplingParams::new(0.7, 3, 0.95, 0.05, 2000 + i).unwrap(),
    }
}

pub fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Dense runs keyed by token sequence; a run serves the positions of any sequence up to
/// where the two part.
#[derive(Default)]
pub struct DenseCache(Vec<(Vec<u32>, Arc<MuseDenseRun>)>);

/// Tokens two sequences share from the start.
pub fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The longest sequence run again for its rejected drafts alone.
const RERUN: usize = 128;

impl DenseCache {
    pub fn get(&mut self, oracle: &MuseDenseOracle, tokens: &[u32]) -> Arc<MuseDenseRun> {
        if let Some((_, r)) = self.0.iter().find(|(t, _)| t.starts_with(tokens)) {
            return r.clone();
        }
        let r = Arc::new(oracle.run(tokens).unwrap());
        self.0.push((tokens.to_vec(), r.clone()));
        r
    }

    /// The run sharing the most of `tokens`, and how many it shares.
    pub fn nearest(&self, tokens: &[u32]) -> Option<(usize, Arc<MuseDenseRun>)> {
        (self.0.iter())
            .map(|(t, r)| (shared(t, tokens), r.clone()))
            .max_by_key(|(n, _)| *n)
    }
}

/// What [`Harness::check_all`] checked.
#[derive(Clone, Copy, Debug, Default)]
pub struct Checked {
    pub records: usize,
    pub rows: usize,
    /// Drafted blocks.
    pub blocks: usize,
    /// Rows of rejected drafts in sequences too long to run again for them.
    pub skipped: usize,
}

pub struct Harness {
    pub eng: Engine<MuseCpuExecutor>,
    pub spec: ModelSpec,
    pub rig: Rig,
    /// Whether the drafts verified are another's ([`Rig::replacing`]).
    pub replaced: bool,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
    pub finished: HashMap<u64, FinishReason>,
    pub cached: HashMap<u64, u32>,
    pub prompts: HashMap<u64, (Vec<u32>, SamplingParams)>,
    pub records: Vec<RowRecord>,
}

impl Harness {
    fn new(
        rig: &Rig,
        cfg: MuseCpuExecutorConfig,
        sched: SchedulerConfig,
        replace: Option<ReplaceDrafts>,
    ) -> Self {
        let mut exec = MuseCpuExecutor::new(rig.model.clone(), rig.drafter.clone(), cfg);
        let replaced = replace.is_some();
        if let Some(f) = replace {
            exec.replace_drafts(f);
        }
        let spec = eidola_engine::executor::Executor::spec(&exec).clone();
        Self {
            eng: Engine::new(exec, sched).expect("valid configuration"),
            spec,
            rig: rig.clone(),
            replaced,
            now: 0,
            outputs: HashMap::new(),
            finished: HashMap::new(),
            cached: HashMap::new(),
            prompts: HashMap::new(),
            records: Vec::new(),
        }
    }

    pub fn oracle(&self) -> MuseDenseOracle<'_> {
        MuseDenseOracle {
            model: &self.rig.model,
            drafter: self.rig.drafter.as_deref(),
            sampleable_vocab_size: self.spec.sampleable_vocab_size,
        }
    }

    pub fn submit(&mut self, req: Request) {
        self.outputs.insert(req.id, Vec::new());
        self.prompts
            .insert(req.id, (req.prompt.clone(), req.sampling));
        self.eng.submit(req).expect("submit");
    }

    /// The memory scan: invariants, zero on free (blocks), reset
    /// slots holding nothing, idle blocks ciphertext, the host tier.
    pub fn check(&self) {
        let kv = self.eng.kv();
        let exec = self.eng.executor();
        kv.check_invariants();
        kv.check_no_reservations();
        let pending = kv.pending_zeros();
        for (g, b) in kv.free_block_set() {
            if !pending.contains(&(g, b)) {
                assert!(
                    exec.block_is_zero(g, b),
                    "free block {g}/{b} holds data with no zero pending"
                );
            }
        }
        let resets = kv.pending_slot_resets();
        for slot in kv.free_slot_set() {
            if !resets.contains(&slot) {
                assert!(
                    exec.slot_state_is_zero(slot),
                    "free slot {slot} holds model state with no reset pending"
                );
            }
        }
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
        let host_zeros = kv.pending_host_zeros();
        for (g, hb) in kv.free_host_set() {
            if !host_zeros.contains(&(g, hb)) {
                assert!(
                    exec.host_block_is_zero(g, hb),
                    "free host block {g}/{hb} holds data with no zero pending"
                );
            }
        }
        for (g, hb) in kv.host_cache_blocks() {
            if !demoting.contains(&(g, hb)) {
                assert!(
                    exec.host_block_is_encrypted(g, hb),
                    "held host block {g}/{hb} holds no ciphertext"
                );
            }
        }
        for (g, b) in kv.cache_blocks().union(&kv.sequence_blocks()) {
            if landing.contains(&(*g, *b)) {
                continue;
            }
            let want = idle.contains(&(*g, *b));
            let device = exec.block_is_encrypted(*g, *b);
            match crypts.get(&(*g, *b)) {
                Some(&encrypt) => assert!(
                    encrypt == want && device != want,
                    "block {g}/{b}: queued crypt disagrees with its state"
                ),
                None => assert_eq!(device, want, "block {g}/{b}: encryption != idle"),
            }
        }
    }

    pub fn flush(&mut self) {
        self.eng.flush().expect("flush");
        self.check();
    }

    pub fn step(&mut self) {
        for e in self.eng.step(self.now).expect("step") {
            self.outputs.entry(e.id).or_default().extend(&e.tokens);
            if let Some(f) = e.finish {
                assert!(self.finished.insert(e.id, f).is_none(), "finished twice");
                self.cached.insert(e.id, e.cached_prompt_tokens);
            }
        }
        self.records.extend(self.eng.executor().take_records());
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

    /// Runs one request to completion, flushes, and returns its output.
    pub fn run_one(&mut self, req: Request) -> Vec<u32> {
        let id = req.id;
        self.submit(req);
        self.run();
        self.flush();
        self.outputs[&id].clone()
    }

    /// Cache blocks group `group` holds.
    pub fn held(&self, group: u32) -> usize {
        let blocks = self.eng.kv().cache_blocks();
        blocks.iter().filter(|(g, _)| *g == group).count()
    }

    /// Checks every finished output against dense generation and every row of every step
    /// against the dense oracle, bit for bit: the logits at every position it computed, the
    /// whole block it drafted, the path it took through it and the tokens it produced.
    pub fn check_all(&mut self) -> Checked {
        let mut cache = DenseCache::default();
        let mut sum = Checked::default();
        let records = std::mem::take(&mut self.records);
        let oracle = self.oracle();
        let mut ids: Vec<u64> = self.finished.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            if self.finished[&id] == FinishReason::Cancelled {
                continue;
            }
            let (prompt, p) = &self.prompts[&id];
            let out = &self.outputs[&id];
            let all = [&prompt[..], out].concat();
            let dense = cache.get(&oracle, &all);
            if let Err(pos) = oracle.check_generation(&dense, prompt.len(), out, p) {
                panic!("request {id}: output diverges from dense generation at {pos}");
            }
        }
        for r in &records {
            let p = r.context_len + r.num_tokens - 1;
            let host = &r.tokens[..=p as usize];
            let dense = cache.get(&oracle, host);
            let at = format!(
                "slot {} context {} n {}",
                r.slot, r.context_len, r.num_tokens
            );
            let rows = r.num_tokens as usize + r.drafts.len();
            assert_eq!(
                (r.target_logits.len(), &r.tokens[host.len()..]),
                (rows, &r.drafts[..])
            );
            if r.drafts.is_empty() {
                assert!(r.block.is_none());
            } else {
                let block = oracle.block(&dense, p, host[p as usize]).unwrap();
                assert!(r.block.as_ref() == Some(&block), "{at}: the block");
                if !self.replaced {
                    let path = expected_path(&block, &r.sampling, u64::from(p) + 1);
                    assert_eq!(r.drafts, path[..r.drafts.len()], "{at}: the path");
                }
                sum.blocks += 1;
            }
            let (mut same, mut dense) = cache.nearest(&r.tokens).unwrap();
            if same < r.tokens.len() && r.tokens.len() <= RERUN {
                (same, dense) = (r.tokens.len(), cache.get(&oracle, &r.tokens));
            }
            for (pos, l) in &r.target_logits {
                if *pos as usize >= same {
                    sum.skipped += 1;
                    continue;
                }
                assert_eq!(bits(l), bits(dense.target(*pos)), "{at}: logits at {pos}");
                sum.rows += 1;
            }
            for (i, token) in r.produced.iter().enumerate() {
                let pos = p + i as u32;
                if pos as usize >= same {
                    sum.skipped += 1;
                    continue;
                }
                assert_eq!(
                    *token,
                    oracle.sample(&dense, pos, &r.sampling),
                    "after {pos}"
                );
                // Every token but the last is a draft the row kept.
                if i + 1 < r.produced.len() {
                    assert_eq!(*token, r.drafts[i], "{at}");
                }
            }
            sum.records += 1;
        }
        sum
    }
}
