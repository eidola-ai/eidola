//! The Qwen4 executor's fast profile alone through the real engine, over the fixture
//! widened to the fast attention's head width ([`fixture_d256`]): one greedy request's
//! tokens are the same whatever shares its batch, however its prompt is chunked, with a
//! prefix-cache hit or without, at every draft width, and after an idle scrub; the memory
//! scan holds after every step. Generic over the device: the planning host device
//! (`tests/qwen4_host.rs`) and a GPU (`tests/qwen4_fast.rs`).
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use eidola_engine::engine::{CacheScope, Engine, SchedulerConfig};
use eidola_engine::executor::{
    Executor, ExecutorError, Maintenance, SeqEntry, StateRow, StateWrite, StepAux, StepInput,
    StepOutput, TableUpdate,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{ModelSpec, NULL_STATE};
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutor;
use eidola_engine_model::qwen4::Qwen4Model;

use super::pair::*;

/// Every target logits row a set of fast executors produced, by the tokens up to and
/// including its position: a function of that prefix alone, whatever the executor, its
/// batch, its chunking, its draft width or its cache held. A row whose prefix an earlier
/// row had must have its bits.
#[derive(Default)]
pub struct Book {
    rows: HashMap<Vec<u32>, Vec<u32>>,
    /// Rows whose prefix an earlier row had (and so compared).
    pub compared: u64,
}

/// A [`Book`] shared by the executors of one scenario.
pub type SharedBook = Arc<Mutex<Book>>;

impl Book {
    pub fn shared() -> SharedBook {
        Arc::new(Mutex::new(Book::default()))
    }

    fn enter(&mut self, prefix: Vec<u32>, row: &[f32]) -> Result<(), ExecutorError> {
        let bits: Vec<u32> = row.iter().map(|v| v.to_bits()).collect();
        match self.rows.get(&prefix) {
            Some(had) if *had != bits => Err(ExecutorError(format!(
                "the logits at position {} differ from an earlier row's of the same prefix",
                prefix.len() - 1
            ))),
            Some(_) => {
                self.compared += 1;
                Ok(())
            }
            None => {
                self.rows.insert(prefix, bits);
                Ok(())
            }
        }
    }
}

/// The fast executor, entering every produced token's logits row in a [`Book`]: each
/// slot's tokens followed from its first row (a prefix hit's first row taken from the
/// submitted prompt it continues) through every host token and every produced token.
pub struct Logged<D: Qwen4Device> {
    pub inner: Qwen4CudaExecutor<D>,
    book: SharedBook,
    prompts: Arc<Mutex<Vec<Vec<u32>>>>,
    slots: HashMap<u32, Vec<u32>>,
    /// The states saved from slots' bases and tails ([`Maintenance::SaveState`]).
    pub saves: u64,
}

impl<D: Qwen4Device> std::ops::Deref for Logged<D> {
    type Target = Qwen4CudaExecutor<D>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<D: Qwen4Device> Logged<D> {
    /// The tokens before a row's host tokens: the slot's, or a submitted prompt's whose
    /// tokens there are the row's.
    fn before(&self, slot: u32, ctx: usize, host: &[u32]) -> Option<Vec<u32>> {
        if ctx == 0 {
            return Some(Vec::new());
        }
        if let Some(h) = self.slots.get(&slot) {
            return (h.len() >= ctx).then(|| h[..ctx].to_vec());
        }
        let prompts = self.prompts.lock().expect("the prompts");
        let mut found = prompts
            .iter()
            .filter(|p| p.len() >= ctx + host.len() && p[ctx..ctx + host.len()] == *host)
            .map(|p| p[..ctx].to_vec());
        let first = found.next()?;
        let unique = found.all(|p| p == first);
        unique.then_some(first)
    }
}

impl<D: Qwen4Device> Executor for Logged<D> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        for m in &step.maintenance {
            match m {
                Maintenance::ResetSlot { slot } => {
                    self.slots.remove(slot);
                }
                Maintenance::SaveState { .. } => self.saves += 1,
                _ => {}
            }
        }
        let mut s = step.clone();
        s.return_logits = true;
        let mut out = self.inner.execute(&s)?;
        let logits = out
            .logits
            .take()
            .ok_or_else(|| ExecutorError("the executor returned no logits".into()))?;
        let mut book = self.book.lock().expect("the book");
        for (i, (e, rows)) in step.seqs.iter().zip(logits).enumerate() {
            let start = e.token_start as usize;
            let host = &step.token_ids[start..start + e.num_tokens as usize];
            let Some(mut h) = self.before(e.slot, e.context_len as usize, host) else {
                self.slots.remove(&e.slot);
                continue;
            };
            h.extend_from_slice(host);
            if e.sample {
                let produced = out.row(i).to_vec();
                for (j, row) in rows.iter().enumerate() {
                    let mut prefix = h.clone();
                    prefix.extend_from_slice(&produced[..j]);
                    book.enter(prefix, row)?;
                }
                h.extend_from_slice(&produced);
            }
            self.slots.insert(e.slot, h);
        }
        Ok(out)
    }
}

/// The fast executor alone, its logits entered in a [`Book`], the memory scan after every
/// step.
pub struct Solo<D: Qwen4Device> {
    pub eng: Engine<Logged<D>>,
    pub now: u64,
    pub outputs: HashMap<u64, Vec<u32>>,
    prompts: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl<D: Qwen4Device> Solo<D> {
    /// An executor of geometry `g` (scaled to the fast profile's blocks), entering its
    /// logits in `book`.
    pub fn logged(
        model: &Arc<Qwen4Model>,
        dev: D,
        g: &Geometry,
        sched: SchedulerConfig,
        book: &SharedBook,
    ) -> Self {
        let (_, mut cfg) = for_profile(dev.profile(), cpu_config(g), cuda_config_for(g, model));
        cfg.record = false;
        let mut ex = Qwen4CudaExecutor::new(dev, model, cfg).expect("the executor");
        on_thread_path(&mut ex);
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let ex = Logged {
            inner: ex,
            book: book.clone(),
            prompts: prompts.clone(),
            slots: HashMap::new(),
            saves: 0,
        };
        Solo {
            eng: Engine::new(ex, sched).expect("a valid configuration"),
            now: 0,
            outputs: HashMap::new(),
            prompts,
        }
    }

    pub fn submit(&mut self, req: eidola_engine::engine::Request) {
        self.outputs.insert(req.id, Vec::new());
        self.prompts
            .lock()
            .expect("the prompts")
            .push(req.prompt.clone());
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
/// produce (its logits entered in `book`).
fn alone<D: Qwen4Device>(
    model: &Arc<Qwen4Model>,
    make: &dyn Fn() -> D,
    book: &SharedBook,
) -> Vec<u32> {
    assert_eq!(model.config().attention.head_dim, FAST_HEAD_DIM);
    let mut s = Solo::logged(model, make(), &Geometry::plain(0), sched(256, false), book);
    s.submit(probe(PROBE, CacheScope::Private));
    s.run();
    let out = s.outputs[&PROBE].clone();
    assert_eq!(out.len(), PROBE_TOKENS as usize);
    out
}

/// Greedy tokens, and every logits row, independent of the batch, the chunking and the
/// draft width.
pub fn batch_chunk_and_width<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let book = Book::shared();
    let want = alone(&model, make, &book);
    for k in [0u32, 1, 2, 3] {
        for chunk in [256u32, 7, 1] {
            for (others_n, late) in [(0u64, false), (4, false), (4, true)] {
                let g = Geometry::plain(k);
                let mut s = Solo::logged(&model, make(), &g, sched(chunk, k > 0), &book);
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
    let compared = book.lock().expect("the book").compared;
    assert!(
        compared >= 35 * u64::from(PROBE_TOKENS),
        "{compared} logits rows compared"
    );
}

/// Every request's tokens, greedy and sampled, and every logits row, the same with the
/// overlap on and off (`with_overlap`): a drafted batch prefilled in chunks, the probe
/// among requests of every sampling kind.
pub fn overlap_on_and_off<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let book = Book::shared();
    let run = |on: bool| {
        let mut outputs = None;
        with_overlap(on, || {
            let mut s = Solo::logged(&model, make(), &Geometry::plain(3), sched(7, true), &book);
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

/// Greedy tokens, and every logits row, independent of a prefix-cache hit, and the same
/// again after the idle scrub cleared the scratch.
pub fn hits_and_scrubs<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let book = Book::shared();
    let want = alone(&model, make, &book);
    for k in [0u32, 3] {
        let mut s = Solo::logged(
            &model,
            make(),
            &Geometry::plain(k),
            sched(256, k > 0),
            &book,
        );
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

/// A conversation whose recurrent states resume at the DeltaNet's chunk boundaries: each
/// turn continues the last from its cached prefix (a hit at a block boundary, ending a
/// chunk), drafting turns leave their slots after accepted drafts crossed a boundary (the
/// state saved from the slot's base and tail), and, with a host tier, other scopes'
/// requests demote the conversation's snapshots before the next turn promotes them. Every
/// logits row the same bits as the same prefix's computed from the start, undrafted and
/// alone.
pub fn chunk_boundaries<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let book = Book::shared();
    let mut prompts = Vec::new();
    for (k, tiered) in [(0u32, false), (3, false), (3, true)] {
        let g = Geometry {
            host: if tiered { 64 } else { 0 },
            host_buffers: if tiered { 16 } else { 0 },
            buffers: if tiered { 12 } else { 128 },
            blocks: if tiered { 40 } else { 512 },
            ..Geometry::plain(k)
        };
        let mut s = Solo::logged(&model, make(), &g, sched(256, k > 0), &book);
        let mut rng = TestRng(91 + u64::from(k) + u64::from(tiered));
        let mut convo = probe_prompt();
        for turn in 0..3u64 {
            let id = 2000 + 10 * u64::from(k) + 100 * u64::from(tiered) + turn;
            if turn > 0 {
                convo.extend(rng.tokens(if turn == 1 { 5 } else { 13 }, VOCAB));
            }
            prompts.push(convo.clone());
            let hits = s.eng.stats().prefix_hit_tokens;
            s.submit(request(
                id,
                convo.clone(),
                SamplingParams::greedy(),
                12,
                keyed(11),
            ));
            s.run();
            if turn > 0 {
                assert!(
                    s.eng.stats().prefix_hit_tokens >= hits + 64,
                    "width {k}, turn {turn}: no prefix hit"
                );
            }
            convo.extend(&s.outputs[&id]);
            if tiered {
                for filler in 0..4u64 {
                    let other = 5000 + 10 * turn + filler;
                    s.submit(request(
                        other,
                        rng.tokens(50, VOCAB),
                        params(other),
                        2,
                        keyed(12),
                    ));
                }
                s.run();
            }
        }
        if k > 0 {
            assert!(s.eng.stats().drafted > 0, "width {k}: nothing drafted");
        }
    }
    let before = book.lock().expect("the book").compared;
    for (n, prompt) in prompts.into_iter().enumerate() {
        let mut s = Solo::logged(
            &model,
            make(),
            &Geometry::plain(0),
            sched(256, false),
            &book,
        );
        s.submit(request(
            9000 + n as u64,
            prompt,
            SamplingParams::greedy(),
            12,
            CacheScope::Private,
        ));
        s.run();
    }
    let compared = book.lock().expect("the book").compared - before;
    assert!(
        compared >= 9 * 12,
        "{compared} logits rows compared against the start"
    );
}

/// A row of `n` of `tokens` from `ctx` in `slot` (its blocks `1 + index` of every group),
/// its state from `base` at `base_len`, storing the states `writes` names, sampling
/// nothing.
fn row_step<D: Qwen4Device>(
    ex: &Qwen4CudaExecutor<D>,
    tokens: &[u32],
    (ctx, n): (u32, u32),
    (base, base_len): (u32, u32),
    writes: &[(u32, u32)],
) -> StepInput {
    let spec = ex.spec();
    let bs = spec.block_size;
    let groups = u32::try_from(spec.kv_groups.len()).expect("groups");
    let blocks = ctx.div_ceil(bs)..(ctx + n).div_ceil(bs);
    let history = spec.token_history;
    StepInput {
        bucket: *spec
            .buckets
            .iter()
            .find(|b| b.max_tokens >= n)
            .expect("a bucket that holds the row"),
        maintenance: Vec::new(),
        kv_keys: Vec::new(),
        table_updates: (0..groups)
            .flat_map(|group| {
                blocks.clone().map(move |index| TableUpdate {
                    slot: 0,
                    group,
                    index,
                    block: 1 + index,
                })
            })
            .collect(),
        seqs: vec![SeqEntry {
            slot: 0,
            token_start: 0,
            num_tokens: n,
            context_len: ctx,
            num_drafts: 0,
            sample: false,
            sampling: SamplingParams::greedy(),
        }],
        token_ids: tokens[ctx as usize..(ctx + n) as usize].to_vec(),
        positions: (ctx..ctx + n).collect(),
        return_logits: false,
        aux: StepAux {
            chain_start: Vec::new(),
            history_ids: (0..history)
                .map(|x| {
                    let at = i64::from(ctx) - i64::from(history) + i64::from(x);
                    usize::try_from(at).map_or(0, |at| tokens[at])
                })
                .collect(),
            state_rows: vec![StateRow { base, base_len }],
            state_writes: writes
                .iter()
                .map(|&(len, buffer)| StateWrite {
                    row: 0,
                    len,
                    buffer,
                })
                .collect(),
        },
    }
}

/// A state saved from a slot's base and tail ([`Maintenance::SaveState`], as when
/// accepted drafts crossed the boundary) is the state a row stores there, and a prefill
/// split across steps stores the states one step's does: 50 positions in blocks of 16,
/// the states at 32 and 48 stored by one row, by a row of 40 and one of 10, and by those
/// rows with the state at 48 saved after them.
pub fn saved_states<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let model = fixture_d256();
    let tokens = TestRng(17).tokens(50, VOCAB);
    let images = |split: bool, save: bool| {
        let dev = make();
        // Drafts' room in the tail: the second row's tail of 18 is a drafting slot's.
        let g = Geometry::plain(3);
        let (_, mut cfg) = for_profile(dev.profile(), cpu_config(&g), cuda_config_for(&g, &model));
        cfg.record = false;
        let mut ex = Qwen4CudaExecutor::new(dev, &model, cfg).expect("the executor");
        assert_eq!(ex.spec().block_size, 16);
        if split {
            ex.execute(&row_step(
                &ex,
                &tokens,
                (0, 40),
                (NULL_STATE, 0),
                &[(32, 1)],
            ))
            .expect("the first row");
            let writes: &[(u32, u32)] = if save { &[] } else { &[(48, 2)] };
            ex.execute(&row_step(&ex, &tokens, (40, 10), (1, 32), writes))
                .expect("the second row");
        } else {
            let writes = [(32, 1), (48, 2)];
            ex.execute(&row_step(&ex, &tokens, (0, 50), (NULL_STATE, 0), &writes))
                .expect("the row");
        }
        if save {
            let mut step = row_step(&ex, &tokens, (0, 0), (NULL_STATE, 0), &[]);
            step.seqs.clear();
            step.token_ids.clear();
            step.positions.clear();
            step.table_updates.clear();
            step.aux = StepAux::default();
            step.maintenance = vec![Maintenance::SaveState {
                slot: 0,
                len: 48,
                buffer: 2,
            }];
            ex.execute(&step).expect("the save");
        }
        (ex.state_image(1), ex.state_image(2))
    };
    let whole = images(false, false);
    assert!(whole.1.iter().any(|w| *w != 0), "no state stored");
    assert!(images(true, false) == whole, "a prefill split across steps");
    assert!(
        images(true, true) == whole,
        "a state saved from the slot's tail"
    );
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
