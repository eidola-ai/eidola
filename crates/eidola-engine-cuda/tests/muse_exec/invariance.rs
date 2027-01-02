//! Reproducibility between calls, on any device, profile and path: a request's tokens and
//! every logit it is chosen from are the same bits alone or beside others, however its
//! prompt is cut, decoded or prefilled, and from a cached prefix or none. The fast
//! profile serves under this contract.
#![allow(dead_code)]

use std::collections::HashMap;

use eidola_engine::engine::{CacheScope, Engine};
use eidola_engine::executor::{Executor, ExecutorError, Maintenance, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{DraftSteps, ModelSpec};
use eidola_engine_cuda::muse::abi::PathSeq;
use eidola_engine_cuda::muse::{MuseCudaExecutor, MuseCudaExecutorConfig, MuseDevice};

use super::Path;
use super::pair::{TestRng, VOCAB, bits, config, executor, keyed, params, request, sched};

/// Logits bits by the tokens they follow.
pub type Book = HashMap<Vec<u32>, Vec<u32>>;

/// Keeps every produced token's logits under the tokens before it: the slot's history,
/// rebuilt from the steps and, for a slot starting past position 0, from the prompts.
pub struct Recorder<E: Executor> {
    pub inner: E,
    pub book: Book,
    /// Times a prefix had other logits than the first time.
    pub conflicts: u32,
    digest: fn(&[f32]) -> Vec<u32>,
    texts: Vec<Vec<u32>>,
    /// Each slot's tokens, `None` where it started past position 0 and no text told them.
    history: HashMap<u32, Option<Vec<u32>>>,
}

impl<E: Executor> Recorder<E> {
    /// Over `inner`, whose requests' tokens all start some of `texts`: a slot that
    /// starts past position 0 is known by them. `digest` is what the book keeps of a row.
    pub fn new(inner: E, digest: fn(&[f32]) -> Vec<u32>, texts: Vec<Vec<u32>>) -> Self {
        Recorder {
            inner,
            book: Book::new(),
            conflicts: 0,
            digest,
            texts,
            history: HashMap::new(),
        }
    }

    /// The tokens before `host`, which stand at position `c`; none where the texts that
    /// hold them there differ before, or none does.
    fn before(&self, c: usize, host: &[u32]) -> Option<Vec<u32>> {
        let of = |t: &&Vec<u32>| t.get(c..c + host.len()) == Some(host);
        let mut all = self.texts.iter().filter(of).map(|t| &t[..c]);
        let first = all.next()?;
        all.all(|t| t == first).then(|| first.to_vec())
    }
}

impl<E: Executor> Executor for Recorder<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        for m in &step.maintenance {
            if let Maintenance::ResetSlot { slot } = m {
                self.history.remove(slot);
            }
        }
        let mut s = step.clone();
        s.return_logits = true;
        let mut out = self.inner.execute(&s)?;
        let logits = out.logits.take().expect("logits");
        for (r, e) in step.seqs.iter().enumerate() {
            let (a, c) = (e.token_start as usize, e.context_len as usize);
            let host = &step.token_ids[a..a + e.num_tokens as usize];
            let held = match self.history.remove(&e.slot) {
                Some(held) => held,
                None => self.before(c, host),
            };
            let Some(mut before) = held else {
                self.history.insert(e.slot, None);
                continue;
            };
            assert_eq!(before.len(), c, "a slot's tokens");
            before.extend(host);
            let n = out.num_tokens[r] as usize;
            for (j, row) in logits[r].iter().enumerate().take(n) {
                let row = (self.digest)(row);
                let old = self.book.insert(before.clone(), row.clone());
                self.conflicts += u32::from(old.is_some_and(|o| o != row));
                if j + 1 < n {
                    before.push(out.tokens[r * out.stride as usize + j]);
                }
            }
            self.history.insert(e.slot, Some(before));
        }
        if step.return_logits {
            out.logits = Some(logits);
        }
        Ok(out)
    }
}

/// One executor under the engine, its steps recorded.
pub struct Run<D: MuseDevice> {
    eng: Engine<Recorder<MuseCudaExecutor<D>>>,
    pub outputs: HashMap<u32, Vec<u32>>,
    pub cached: HashMap<u32, u32>,
    now: u64,
}

/// A request: its id, prompt, sampling, most tokens, and cache key, if it has one.
pub type Ask = (u32, Vec<u32>, SamplingParams, u32, Option<u32>);

impl<D: MuseDevice> Run<D> {
    /// `asks` are known from the start; each of them is submitted by [`Run::ask`].
    pub fn new(dev: D, path: Path, k: u32, chunk: u32, asks: &[Ask]) -> Self {
        // Sequences past the keys a global layer's split cuts at.
        let longest = asks.iter().map(|a| a.1.len()).max().unwrap_or(0);
        let mut cfg = config(512, 512, k);
        if longest > 900 {
            cfg.num_blocks = 2048;
            cfg.max_model_len = 2048;
        }
        Self::over(dev, path, cfg, chunk, asks)
    }

    /// [`Run::new`] over an executor of `cfg`.
    pub fn over(dev: D, path: Path, cfg: MuseCudaExecutorConfig, chunk: u32, asks: &[Ask]) -> Self {
        let k = cfg.draft_tokens;
        let texts = asks.iter().map(|a| a.1.clone()).collect();
        let rec = Recorder::new(executor(dev, cfg, path), bits, texts);
        Run {
            eng: Engine::new(rec, sched(chunk, k > 0)).expect("config"),
            outputs: HashMap::new(),
            cached: HashMap::new(),
            now: 0,
        }
    }

    pub fn ask(&mut self, (id, prompt, p, max, key): Ask) {
        let cache = key.map_or(CacheScope::Private, keyed);
        (self.eng.submit(request(id, prompt, p, max, cache))).expect("submit");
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
    }

    pub fn finish(&mut self) {
        while self.eng.unfinished() > 0 {
            self.step();
            assert!(self.now < 100_000, "no progress");
        }
        self.eng.flush().expect("flush");
        assert_eq!(self.eng.executor().conflicts, 0, "one prefix, two logits");
    }

    /// Every one of `asks`, a step between each and the next.
    pub fn all(dev: D, path: Path, k: u32, chunk: u32, asks: &[Ask]) -> Self {
        let mut r = Self::new(dev, path, k, chunk, asks);
        for a in asks {
            r.ask(a.clone());
            r.step();
        }
        r.finish();
        r
    }

    pub fn book(&self) -> &Book {
        &self.eng.executor().book
    }

    pub fn rung_steps(&self) -> u64 {
        let s = self.eng.executor().inner.decode_stats();
        s.direct + s.replay
    }
}

/// Prefixes both books hold, whose logits must be the same bits.
pub fn agree(what: &str, a: &Book, b: &Book) -> usize {
    compare(a, b).unwrap_or_else(|e| panic!("{what}: {e}"))
}

/// How many prefixes both books hold, or where their logits differ.
pub fn compare(a: &Book, b: &Book) -> Result<usize, String> {
    let mut n = 0;
    for (prefix, x) in a {
        let Some(y) = b.get(prefix) else { continue };
        if let Some(at) = x.iter().zip(y).position(|(x, y)| x != y) {
            return Err(format!("after {} tokens, word {at} differs", prefix.len()));
        }
        n += 1;
    }
    Ok(n)
}

/// Every check, with prompts of about `len` tokens, `len` at least 20.
pub fn all<D: MuseDevice>(make: &dyn Fn() -> D, path: Path, k: u32, len: u32) {
    let greedy = SamplingParams::greedy();
    let mut rng = TestRng(4242);
    let prompt = rng.tokens(len, VOCAB);
    let one = (1, prompt.clone(), greedy, 12, Some(1));
    let alone = Run::all(make(), path, k, 256, std::slice::from_ref(&one));
    let want = &alone.outputs[&1];

    let mut asks: Vec<Ask> = (10..17)
        .map(|id| {
            let n = 3 + rng.below(2 * len);
            (id, rng.tokens(n, VOCAB), params(id), 6 + id, Some(2))
        })
        .collect();
    asks.insert(3, one.clone());
    let crowd = Run::all(make(), path, k, 5, &asks);
    assert_eq!(&crowd.outputs[&1], want, "beside others");
    assert!(agree("beside others", alone.book(), crowd.book()) >= 12);

    for chunk in [1, 3, 4, 7, 64] {
        let cut = Run::all(make(), path, k, chunk, std::slice::from_ref(&one));
        assert_eq!(&cut.outputs[&1], want, "chunks of {chunk}");
        assert!(agree("chunks", alone.book(), cut.book()) >= 12);
    }

    for m in [1usize, 4, 9] {
        let mut p = prompt.clone();
        p.extend(&want[..m]);
        let ask = (1, p, greedy, 1, None);
        let prefilled = Run::all(make(), path, k, 6, &[ask]);
        let n = agree("prefilled", alone.book(), prefilled.book());
        assert_eq!(n, 1, "prefilled through {m}");
    }

    let mut turn = prompt.clone();
    turn.extend(want);
    turn.extend(TestRng(77).tokens(6, VOCAB));
    let next = (2, turn, greedy, 8, Some(1));
    let mut hit = Run::new(make(), path, k, 256, &[one.clone(), next.clone()]);
    hit.ask(one);
    hit.finish();
    hit.ask(next.clone());
    hit.finish();
    assert!(hit.cached[&2] > 0, "the second turn hit nothing");
    let fresh = Run::all(make(), path, k, 256, &[next]);
    assert_eq!(hit.outputs[&2], fresh.outputs[&2], "after a hit");
    assert!(agree("after a hit", hit.book(), fresh.book()) >= 8);
}

/// One workload by each of `paths`: the same tokens and logits bits.
pub fn across_paths<D: MuseDevice>(make: &dyn Fn() -> D, paths: &[Path], k: u32, len: u32) {
    let mut rng = TestRng(99);
    let asks: Vec<Ask> = (0..9)
        .map(|id| {
            let n = 1 + rng.below(len);
            (id, rng.tokens(n, VOCAB), params(id), 16, None)
        })
        .collect();
    let first = Run::all(make(), paths[0], k, 7, &asks);
    for &path in &paths[1..] {
        let r = Run::all(make(), path, k, 7, &asks);
        assert!(
            r.rung_steps() > 8,
            "{path:?}: {} rung steps",
            r.rung_steps()
        );
        assert_eq!(r.outputs, first.outputs, "{path:?}");
        let n = agree("another path", first.book(), r.book());
        assert_eq!(n, first.book().len(), "{path:?}: prefixes compared");
    }
}

/// Prompts that arrive while others decode, in chunks longer than any decoding row, after
/// hits and fresh, past the window and the 1,024 keys a global layer's split cuts at: the
/// same tokens and logits bits whether the decoding rows attend in the prefill's launch or
/// in one of their own, and whatever the chunks.
pub fn apart<D: MuseDevice>(make: &dyn Fn() -> D, path: Path, k: u32) {
    let mut rng = TestRng(271);
    let shared = rng.tokens(60, VOCAB);
    let asks: Vec<Ask> = (0..14)
        .map(|id| {
            let n = 1 + rng.below([30, 200][id as usize % 2]);
            let mut prompt = if id % 3 == 0 { shared.clone() } else { vec![] };
            prompt.extend(rng.tokens(n, VOCAB));
            if id == 9 {
                prompt = rng.tokens(1010, VOCAB);
            }
            // One that ends within a step's drafts of its most tokens.
            (id, prompt, params(id), 14 + id % 5, Some(id % 3))
        })
        .collect();
    let steps = |r: &Run<D>| r.eng.executor().inner.apart_steps();
    let beside = Run::all(make(), path, k, 64, &asks);
    assert_eq!(steps(&beside), 0);
    for chunk in [18, 64, 256] {
        let r = Run::all(make(), path.apart(), k, chunk, &asks);
        assert!(steps(&r) >= 8, "{path:?}: {} steps apart", steps(&r));
        assert!(r.cached.values().any(|&n| n > 0), "no hit");
        assert_eq!(r.outputs, beside.outputs, "{path:?}: chunks of {chunk}");
        let n = agree("apart", beside.book(), r.book());
        assert!(n >= 14 * 14, "{n} prefixes");
    }
}

/// A prompt past the 1,024 keys a global layer's split cuts at, in chunks that end on
/// either side of them, then decoded: the same tokens and logits bits.
pub fn past_the_split<D: MuseDevice>(make: &dyn Fn() -> D, path: Path, k: u32) {
    let prompt = TestRng(31).tokens(1018, VOCAB);
    let ask = (1, prompt, SamplingParams::greedy(), 12, None);
    let run = |chunk| Run::all(make(), path, k, chunk, std::slice::from_ref(&ask));
    let (whole, cut) = (run(256), run(100));
    assert_eq!(whole.outputs, cut.outputs, "{path:?}");
    assert!(agree("past the split", whole.book(), cut.book()) >= 12);

    let mut turn = ask.1.clone();
    turn.extend(&whole.outputs[&1]);
    let (last, before) = (turn.pop().expect("a token"), turn);
    let next = (2, before, SamplingParams::greedy(), 1, None);
    let prefilled = Run::all(make(), path, k, 256, std::slice::from_ref(&next));
    assert_eq!(prefilled.outputs[&2], [last], "{path:?}");
    assert_eq!(agree("prefilled", whole.book(), prefilled.book()), 1);
}

/// What the logits of `a` and `b` differ by where both computed a prefix: the positions,
/// how many choose the same token greedily, and the largest and mean distance.
pub fn deviation(a: &Book, b: &Book) -> String {
    let (mut n, mut same, mut worst, mut sum, mut all) = (0, 0, 0f32, 0f64, 0f64);
    let of = |v: &[u32]| v.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>();
    let best =
        |v: &[f32]| (v.iter().enumerate()).fold(0, |at, (i, x)| if *x > v[at] { i } else { at });
    for (prefix, x) in a {
        let Some(y) = b.get(prefix) else { continue };
        let (x, y) = (of(x), of(y));
        n += 1;
        same += u32::from(best(&x) == best(&y));
        for (x, y) in x.iter().zip(&y) {
            let d = (x - y).abs();
            (worst, sum, all) = (worst.max(d), sum + f64::from(d), all + 1.0);
        }
    }
    format!(
        "{n} positions, {same} with the same best, |difference| at most {worst}, mean {}",
        sum / all
    )
}

/// The logits of a few greedy requests, to compare two profiles by.
pub fn book<D: MuseDevice>(make: &dyn Fn() -> D) -> Book {
    let mut rng = TestRng(8);
    let asks: Vec<Ask> = (0..8)
        .map(|id| {
            (
                id,
                rng.tokens(5 + 9 * id, VOCAB),
                SamplingParams::greedy(),
                12,
                None,
            )
        })
        .collect();
    Run::all(make(), super::EAGER, 0, 64, &asks).book().clone()
}

/// Greedy and sampled requests at each draft width, fewest first: the same tokens, and
/// the same logits bits wherever both computed a prefix.
pub fn widths<D: MuseDevice>(make: &dyn Fn() -> D, path: Path, widths: &[u32]) {
    let mut rng = TestRng(55);
    let asks: Vec<Ask> = (0..6)
        .map(|id| {
            let n = 1 + rng.below(50);
            (id, rng.tokens(n, VOCAB), params(id), 20, Some(id))
        })
        .collect();
    let first = Run::all(make(), path, widths[0], 7, &asks);
    for &k in &widths[1..] {
        let r = Run::all(make(), path, k, 7, &asks);
        assert_eq!(r.outputs, first.outputs, "{path:?}: {k} drafts");
        assert!(agree("another width", first.book(), r.book()) >= 6 * 20);
    }
}

/// A load that crosses the draft steps both ways, twice over, in pools too small for it with
/// a host tier behind them, and then a next turn of its conversations: every reply, and
/// every logit it is chosen from, is the undrafted one's. At least 20 replies were made at
/// more than one width, and rungs ran steps of every width.
pub fn stepped<D: MuseDevice>(make: &dyn Fn() -> D, path: Path) {
    let _guard = super::memlock_guard();
    let steps = DraftSteps::parse("7:2-4,3:6-9,0").expect("steps");
    let mut rng = TestRng(610);
    let asks: Vec<Ask> = (0..36)
        .map(|id| {
            let n = 3 + rng.below(30);
            (id, rng.tokens(n, VOCAB), params(id), 12 + id % 9, Some(id))
        })
        .collect();
    let plain = Run::all(make(), path, 0, 7, &asks);
    // Each conversation goes on after its first reply.
    let next: Vec<Ask> = (asks.iter().take(8))
        .map(|(id, prompt, p, max, key)| {
            let more = TestRng(u64::from(900 + id)).tokens(5, VOCAB);
            let turn = [&prompt[..], &plain.outputs[id], &more].concat();
            (100 + id, turn, *p, *max, *key)
        })
        .collect();
    let plain_next = Run::all(make(), path, 0, 64, &next);

    let mut cfg = config(50, 50, steps.widest());
    (cfg.host_blocks, cfg.window_host_blocks) = (160, 120);
    cfg.draft_steps = Some(steps.clone());
    let all = [&asks[..], &next[..]].concat();
    let mut r = Run::over(make(), path, cfg, 7, &all);
    let (mut waiting, mut of) = (all.iter(), HashMap::<u32, Vec<u32>>::new());
    let (mut by_width, mut changes, mut last) = (HashMap::<u32, u64>::new(), 0, 7);
    let mut begun = 0;
    for turn in 0..10_000 {
        // The next turns only once every first one has ended.
        let most = [2, 7, 14, 5, 1][turn / 9 % 5];
        while begun < all.len()
            && r.eng.unfinished() < most
            && (begun != asks.len() || r.eng.unfinished() == 0)
        {
            r.ask(waiting.next().expect("one more").clone());
            begun += 1;
        }
        let (rungs, drafted) = (r.rung_steps(), r.eng.stats().drafted);
        r.step();
        let width = r.eng.draft_width();
        // A step that ran short of KV drafted nothing, whatever its width.
        let drew = match r.eng.stats().drafted > drafted {
            true => width,
            false => 0,
        };
        changes += u32::from(width != last);
        last = width;
        *by_width.entry(drew).or_default() += r.rung_steps() - rungs;
        for (id, out) in &r.outputs {
            if !out.is_empty() && !r.cached.contains_key(id) {
                let seen = of.entry(*id).or_default();
                if !seen.contains(&width) {
                    seen.push(width);
                }
            }
        }
        if begun == all.len() && r.eng.unfinished() == 0 {
            break;
        }
    }
    r.finish();
    for (id, want) in plain.outputs.iter().chain(&plain_next.outputs) {
        assert_eq!(&r.outputs[id], want, "{path:?}: request {id}");
    }
    assert!(agree("across steps", plain.book(), r.book()) > 300);
    agree("after a hit", plain_next.book(), r.book());
    let crossed = of.values().filter(|w| w.len() > 1).count();
    assert!(
        changes >= 4 && crossed >= 20,
        "{changes} changes, {crossed} replies"
    );
    assert!(r.eng.stats().preemptions > 0, "nothing was preempted");
    assert!(next.iter().any(|a| r.cached[&a.0] > 0), "no next turn hit");
    if path.decode != eidola_engine_cuda::muse::executor::DecodePath::Eager {
        for w in [0, 3, 7] {
            assert!(by_width.get(&w) > Some(&5), "rungs by width: {by_width:?}");
        }
    }
}

/// Drafts that are right up to a depth and wrong there, at every depth from none to all of
/// `k`: a step keeps exactly the right ones, so the requests end in the steps that takes,
/// with the tokens they have undrafted. On a host device, whose drafts can be replaced.
pub fn wrong_at_each_depth<D: MuseDevice>(make: &dyn Fn() -> D, path: Path, k: u32) {
    const TOKENS: u32 = 33;
    let asks: Vec<Ask> = (0..3)
        .map(|id| {
            let p = SamplingParams::random(0.8, 70 + u64::from(id)).expect("params");
            (
                id,
                TestRng(id.into()).tokens(5 + id, VOCAB),
                p,
                TOKENS,
                None,
            )
        })
        .collect();
    // Undrafted, and past the end, so that every draft has a truth.
    let longer: Vec<Ask> = (asks.iter().cloned())
        .map(|a| (a.0, a.1, a.2, TOKENS + k, a.4))
        .collect();
    let truth = Run::all(make(), path, 0, 256, &longer).outputs;
    for depth in 0..=k as usize {
        let (truth_, lens) = (truth.clone(), [5, 6, 7]);
        let replace = move |s: &PathSeq, drafts: &mut [u32]| {
            // A rung's padding has no seed of ours.
            let Some(id) = s.seed.checked_sub(70) else {
                return;
            };
            let id = u32::try_from(id).expect("a small seed");
            let at = usize::try_from(s.first).expect("a position") - lens[id as usize];
            for (i, d) in drafts.iter_mut().enumerate() {
                let right = truth_[&id].get(at + i).copied().unwrap_or(0);
                *d = if i == depth {
                    (right + 1) % VOCAB
                } else {
                    right
                };
            }
        };
        let r = super::replacing(Box::new(replace), || {
            let mut r = Run::new(make(), path, k, 256, &asks);
            asks.iter().cloned().for_each(|a| r.ask(a));
            r.finish();
            r
        });
        for (id, got) in &r.outputs {
            let want = &truth[id][..TOKENS as usize];
            assert_eq!(got, want, "request {id}, wrong at depth {depth}");
        }
        // The prompts' step, then steps of the kept drafts and one token more.
        let steps = u64::from(TOKENS - 1).div_ceil(depth as u64 + 1);
        let s = r.eng.executor().inner.decode_stats();
        let ran = s.eager + s.direct + s.replay;
        assert_eq!(ran, 1 + steps, "{path:?}: wrong at depth {depth}");
    }
}
