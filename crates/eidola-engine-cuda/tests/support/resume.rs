//! Paused conversations resumed after others have filled the state pool, on any executor of
//! a model with recurrent state.
//!
//! Conversations are answered, each answer ending at another place in a block, and pause.
//! Others then run turn after turn in a pool that holds every conversation's current
//! snapshots and nothing more, until the engine has taken back more snapshots than the
//! paused ones left: an order that went by age alone would have taken all of those first.
//! Each paused conversation then goes on, its answer continued or its next turn asked, and
//! must give the tokens and every logit's bits of a request nothing interrupted. Each one that
//! continued its answer then asks its next turn, and is held to the same.
//!
//! [`check`] is an error unless all of that happened: the state pool was under that
//! pressure, the KV pool was not (a conversation whose blocks are gone has nothing to
//! resume), and the executor was given, as the first row of each resumed request, the
//! buffer that conversation's own state at that boundary went into, unwritten since, and no
//! position before it.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, Maintenance, StepInput, StepOutput};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::{SamplingParams, mix64};
use eidola_engine::secret::{BootKey, CacheKey, SaltDeriver};
use eidola_engine::span::MethodMap;
use eidola_engine::spec::ModelSpec;

/// The block size every run here uses, the deployments' own.
pub const BLOCK: u32 = 16;
/// KV blocks a group: enough that no conversation loses one.
pub const KV_BLOCKS: u32 = 512;
pub const SLOTS: u32 = 16;
pub const MAX_LEN: u32 = 512;
/// Tokens a step runs at most.
pub const STEP: u32 = 256;
/// Conversations that run while the others are paused, all at once.
const OTHERS: u32 = 3;
/// Turns each of them takes, and what one adds: the answer, then the next message.
const TURNS: u32 = 5;
const TURN_OUT: u32 = 10;
const TURN_IN: u32 = 14;
/// State buffers of an engine nothing presses on.
pub const AMPLE: u32 = 64;
/// Tokens a resumed request generates: past a boundary, wherever it began.
const OUT: u32 = BLOCK + 2;
/// Tokens a paused conversation's next message adds.
const MESSAGE: u32 = 24;
/// The leading prompt tokens that name a conversation: random, and its own.
const NAME: usize = 32;

/// The most conversations a run pauses. One that has continued its answer keeps three
/// snapshots until its next turn (its first prompt's, the one it went on from, and its
/// newest). They resume one at a time: with no more than these, the third ones fit what the
/// others needed while they ran.
pub const PAUSED: usize = 4;

/// State buffers that hold what everyone resumes from, and no more: the pad; each paused
/// conversation's two snapshots (its prompt's and its answer's); and for each running one
/// those two and the two states its next turn leaves.
pub fn tight(paused: usize) -> u32 {
    1 + 2 * narrow(paused) + 4 * OTHERS
}

/// How a paused conversation goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resume {
    /// Its answer, cut at the length limit, is continued, and its next turn asked after
    /// that.
    ///
    /// The continuation names the prompt that asked for the answer
    /// (`Request::resumed_prompt_tokens`), as a node has it. Every second answer is one that
    /// reasoned: its next turn leaves the reasoning out and goes on from that prompt. The
    /// others' goes on from the whole answer.
    Continued,
    /// Its answer ended; the next turn adds a message.
    NextTurn,
}

/// One run.
#[derive(Clone, Copy, Debug)]
pub struct Case<'a> {
    /// A conversation for each: how far into a block its answer's length goes.
    pub cuts: &'a [u32],
    /// Which prompt each has.
    pub prompts: &'a [u64],
    pub resume: Resume,
    /// The engine's state buffers.
    pub buffers: u32,
    /// Resumes under another client's key, which reaches none of the conversation's
    /// snapshots: its prompt is computed again. For showing that this is an error.
    pub stranger: bool,
}

/// What a run did, for the log.
#[derive(Clone, Copy, Debug)]
pub struct Tally {
    pub resumed: usize,
    /// Snapshots the paused conversations left.
    pub left: usize,
    /// Snapshots taken back while they were paused.
    pub taken: u64,
    /// Paused conversations whose snapshot was saved from the slot, since the drafts their
    /// last step accepted had passed its boundary.
    pub saved: u64,
    /// Tokens whose logits' bits were compared.
    pub logits: usize,
    /// Steps the executors ran.
    pub steps: u64,
    /// Drafts those steps verified, and how many of them they accepted.
    pub proposed: u64,
    pub accepted: u64,
}

fn narrow(n: usize) -> u32 {
    u32::try_from(n).expect("a small count")
}

/// A seeded stream of token ids below `vocab`.
struct Tokens {
    at: u64,
    vocab: u32,
}

impl Tokens {
    fn new(seed: u64, vocab: u32) -> Self {
        Tokens {
            at: mix64(seed),
            vocab,
        }
    }

    fn take(&mut self, n: u32) -> Vec<u32> {
        (0..n)
            .map(|_| {
                self.at = self.at.wrapping_add(0x9e37_79b9_7f4a_7c15);
                u32::try_from(mix64(self.at) % u64::from(self.vocab)).expect("a token")
            })
            .collect()
    }
}

/// A row as the executor was given it.
#[derive(Clone, Copy, Debug)]
struct Row {
    context_len: u32,
    base: u32,
    base_len: u32,
}

/// The executor under the engine, and what it was asked to do.
struct Watch<E> {
    inner: E,
    step: u64,
    /// The prompt tokens each slot's sequence began with, up to [`NAME`]; none for one
    /// resumed past them.
    names: HashMap<u32, Vec<u32>>,
    rows: Vec<Row>,
    /// Every produced token's logits' bits, by its conversation's name (empty for a
    /// resumed one) and the position it follows; a later run of a conversation replaces
    /// an earlier one's.
    logits: BTreeMap<(Vec<u32>, u32), Vec<u32>>,
    /// The buffer each conversation's state at a boundary last went into.
    stored: BTreeMap<(Vec<u32>, u32), u32>,
    /// The step that last wrote or zeroed each state buffer.
    written: HashMap<u32, u64>,
    proposed: u64,
    accepted: u64,
    /// The boundaries a step passed in drafts it accepted, by conversation.
    passed: BTreeSet<(Vec<u32>, u32)>,
}

impl<E: Executor> Executor for Watch<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.step += 1;
        let pool = self.inner.spec().kv_groups.len();
        for m in &step.maintenance {
            let buffer = match *m {
                Maintenance::Zero { group, block } if group as usize == pool => block,
                Maintenance::Promote { group, block, .. } if group as usize == pool => block,
                Maintenance::SaveState { slot, len, buffer } => {
                    let name = self.names.get(&slot).cloned().unwrap_or_default();
                    self.stored.insert((name, len), buffer);
                    buffer
                }
                Maintenance::ResetSlot { slot } => {
                    self.names.remove(&slot);
                    continue;
                }
                _ => continue,
            };
            self.written.insert(buffer, self.step);
        }
        for (e, aux) in step.seqs.iter().zip(&step.aux) {
            let state = aux.state.as_ref().expect("a model with recurrent state");
            self.rows.push(Row {
                context_len: e.context_len,
                base: state.base.base,
                base_len: state.base.base_len,
            });
            let name = self.names.entry(e.slot).or_default();
            let at = e.context_len as usize;
            if at == 0 || name.len() < at.min(NAME) {
                name.clear();
            }
            if name.len() == at && at < NAME {
                let host = &step.token_ids[e.token_start as usize..][..e.num_tokens as usize];
                name.extend(host.iter().take(NAME - at));
            }
            for w in &state.writes {
                self.stored.insert((name.clone(), w.len), w.buffer);
                self.written.insert(w.buffer, self.step);
            }
        }
        let mut asked = step.clone();
        asked.return_logits = true;
        let mut out = self.inner.execute(&asked)?;
        for (e, n) in step.seqs.iter().zip(&out.num_tokens) {
            let accepted = n.saturating_sub(1);
            self.proposed += u64::from(e.num_drafts);
            self.accepted += u64::from(accepted);
            let host = e.context_len + e.num_tokens;
            let last = (host + accepted) / BLOCK * BLOCK;
            if last > host {
                self.passed.insert((self.names[&e.slot].clone(), last));
            }
        }
        let logits = out.logits.take().expect("logits were asked for");
        for (e, row) in step.seqs.iter().zip(logits) {
            let last = e.context_len + e.num_tokens - 1;
            for (at, token) in (last..).zip(&row) {
                let bits = token.iter().map(|x| x.to_bits()).collect();
                self.logits.insert((self.names[&e.slot].clone(), at), bits);
            }
        }
        Ok(out)
    }
}

/// What one request was given.
struct Answer {
    tokens: Vec<u32>,
    cached: u32,
    finish: FinishReason,
}

struct Bench<E: Executor> {
    eng: Engine<Watch<E>>,
    now: u64,
    next_id: u64,
}

impl<E: Executor> Bench<E> {
    fn new(exec: E) -> Self {
        assert_eq!(exec.spec().block_size, BLOCK);
        let config = SchedulerConfig {
            max_batched_tokens: STEP,
            max_seqs: SLOTS,
            // At least a chunk of a model that runs its prompts in chunks.
            max_prefill_chunk: 64,
            eos_token_ids: Vec::new(),
            speculative: exec.spec().max_draft_tokens > 0,
            cache: CachePolicy::default(),
            sweep_interval_ms: 1000,
        };
        let watch = Watch {
            inner: exec,
            step: 0,
            names: HashMap::new(),
            rows: Vec::new(),
            logits: BTreeMap::new(),
            stored: BTreeMap::new(),
            written: HashMap::new(),
            proposed: 0,
            accepted: 0,
            passed: BTreeSet::new(),
        };
        Bench {
            eng: Engine::new(watch, config).expect("a valid configuration"),
            now: 0,
            next_id: 0,
        }
    }

    /// Runs `reqs` together to their ends, in their order.
    fn run(&mut self, reqs: Vec<Request>) -> Vec<Answer> {
        let first = self.next_id;
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); reqs.len()];
        let mut ends: Vec<Option<(u32, FinishReason)>> = vec![None; reqs.len()];
        for mut req in reqs {
            req.id = self.next_id;
            self.next_id += 1;
            self.eng.submit(req).expect("submit");
        }
        let mut steps = 0;
        while self.eng.unfinished() > 0 {
            for e in self.eng.step(self.now).expect("step") {
                let i = usize::try_from(e.id - first).expect("small");
                tokens[i].extend(&e.tokens);
                if let Some(f) = e.finish {
                    ends[i] = Some((e.cached_prompt_tokens, f));
                }
            }
            self.now += 1;
            steps += 1;
            assert!(steps < 100_000, "no progress");
        }
        self.eng.flush().expect("flush");
        self.eng.kv().check_invariants();
        (tokens.into_iter().zip(ends))
            .map(|(tokens, end)| {
                let (cached, finish) = end.expect("finished");
                Answer {
                    tokens,
                    cached,
                    finish,
                }
            })
            .collect()
    }

    /// The logits' bits behind the `n` tokens that follow a prompt of `len` tokens, of the
    /// conversation `name`.
    fn logits(&self, name: &[u32], len: u32, n: u32) -> Vec<&Vec<u32>> {
        let all = &self.eng.executor().logits;
        (len - 1..len - 1 + n)
            .map(|at| all.get(&(name.to_vec(), at)).expect("a produced token"))
            .collect()
    }
}

/// A greedy request for `prompt`, whose `generated` ranges the model sampled.
/// It names no earlier prompt, as a node has it for a turn's first request.
fn ask(prompt: &[u32], generated: &[Range<u32>], max_tokens: u32, cache: CacheScope) -> Request {
    Request {
        id: 0,
        prompt: prompt.to_vec(),
        sampling: SamplingParams::greedy(),
        max_tokens,
        stop_token_ids: Vec::new(),
        cache,
        required_cached_tokens: 0,
        generated_spans: generated.to_vec(),
        resumed_prompt_tokens: 0,
    }
}

fn keyed(n: usize) -> CacheScope {
    let n = u8::try_from(n).expect("a few conversations");
    let boot = SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32]));
    CacheScope::Keyed(boot.lineage(&CacheKey::from_bytes([n; 32])))
}

/// The paused conversations' prompt length and the least length of an answer. The prompt's
/// own snapshot and the answer's are in different blocks, so the one is no stand-in for the
/// other.
fn shape(resume: Resume) -> (u32, u32) {
    match resume {
        Resume::Continued => (240, 40),
        Resume::NextTurn => (270, 20),
    }
}

/// The paused conversations' prompt `which`.
fn prompt(resume: Resume, which: u64, vocab: u32) -> Vec<u32> {
    let (len, _) = shape(resume);
    Tokens::new(u64::from(len) + 1000 * which, vocab).take(len)
}

/// The prompts looked through for an answer that ends inside accepted drafts.
const CANDIDATES: u64 = 24;

/// The cut whose answer's last token is the first past a boundary, and up to `most` prompts
/// whose uninterrupted answer passes that boundary in drafts a step accepted: cut there, the
/// answer ends inside them, and its snapshot can only be saved from the slot.
pub fn inside_drafts<E: Executor>(
    make: &dyn Fn(u32) -> E,
    vocab: u32,
    resume: Resume,
    most: usize,
) -> (u32, Vec<u64>) {
    let (prompt_len, shortest) = shape(resume);
    let end = (prompt_len + shortest - 1).next_multiple_of(BLOCK);
    let cut = end + 1 - prompt_len - shortest;
    let mut b = Bench::new(make(AMPLE));
    let mut found = Vec::new();
    let all: Vec<u64> = (0..CANDIDATES).collect();
    for some in all.chunks(PAUSED) {
        let prompts: Vec<_> = some.iter().map(|&c| prompt(resume, c, vocab)).collect();
        b.run(
            (prompts.iter())
                .map(|p| ask(p, &[], shortest + cut + OUT, CacheScope::Private))
                .collect(),
        );
        let passed = &b.eng.executor().passed;
        found.extend(
            (some.iter().zip(&prompts))
                .filter(|(_, p)| passed.contains(&(p[..NAME].to_vec(), end)))
                .map(|(&c, _)| c),
        );
        if found.len() >= most {
            break;
        }
    }
    found.truncate(most);
    (cut, found)
}

/// The others' turns, under keys from 200 on.
fn others<E: Executor>(b: &mut Bench<E>, vocab: u32) -> Result<(), String> {
    let mut streams: Vec<Tokens> = (0..OTHERS)
        .map(|c| Tokens::new(900 + u64::from(c), vocab))
        .collect();
    let mut prompts: Vec<Vec<u32>> = streams.iter_mut().map(|s| s.take(40)).collect();
    let mut spans: Vec<Vec<Range<u32>>> = vec![Vec::new(); prompts.len()];
    for turn in 0..TURNS {
        let reqs = (200..)
            .zip(prompts.iter().zip(&spans))
            .map(|(key, (p, s))| ask(p, s, TURN_OUT, keyed(key)))
            .collect();
        for (c, a) in b.run(reqs).into_iter().enumerate() {
            if a.finish != FinishReason::Length {
                return Err(format!(
                    "another conversation's turn {turn}: {:?}",
                    a.finish
                ));
            }
            let from = narrow(prompts[c].len());
            prompts[c].extend(&a.tokens);
            spans[c].push(from..narrow(prompts[c].len()));
            prompts[c].extend(streams[c].take(TURN_IN));
        }
    }
    Ok(())
}

fn same(what: &str, got: &[u32], want: &[u32]) -> Result<(), String> {
    match (0..want.len()).find(|&i| got.get(i) != Some(&want[i])) {
        None if got.len() == want.len() => Ok(()),
        at => Err(format!(
            "{what}: not the uninterrupted run's tokens, from {at:?}"
        )),
    }
}

/// A conversation's snapshot.
#[derive(Clone, Copy, Debug)]
struct Point {
    /// The boundary it is at.
    at: u32,
    buffer: u32,
    /// The last step that may have written it.
    since: u64,
}

/// A paused conversation.
struct Paused {
    cut: u32,
    /// Its prompt and answer.
    held: Vec<u32>,
    /// The answer's place there.
    answer: Range<u32>,
    /// At the last boundary before its prompt's final token.
    asked: Point,
    /// At the last boundary before its answer's.
    end: Point,
}

/// The last boundary before the final token of `len`, the last of which the model sampled.
fn boundary(len: u32) -> u32 {
    (len - 1) / BLOCK * BLOCK
}

/// The last one before the final token of a prompt of `len` that holds no answer, where
/// `spec` has a state to resume from: one that runs prompts in chunks has fewer.
fn prompt_boundary(spec: &ModelSpec, len: u32) -> u32 {
    let at = boundary(len);
    spec.chunk_grid().map_or(at, |grid| {
        MethodMap::new(grid, BLOCK, len, &[]).legal_at_or_before(at)
    })
}

/// Runs `case` on executors `make` builds with a number of state buffers, over prompts of
/// ids below `vocab`. An error says what did not hold.
pub fn check<E: Executor>(
    make: &dyn Fn(u32) -> E,
    vocab: u32,
    case: &Case,
) -> Result<Tally, String> {
    assert!(case.cuts.len() <= PAUSED);
    let (prompt_len, shortest) = shape(case.resume);
    assert_eq!(case.cuts.len(), case.prompts.len());
    let prompts: Vec<Vec<u32>> = (case.prompts.iter())
        .map(|&which| prompt(case.resume, which, vocab))
        .collect();
    // Nothing interrupts these, and nothing is cached for them.
    let mut plain = Bench::new(make(AMPLE));
    let uncut = plain.run(
        (case.cuts.iter().zip(&prompts))
            .map(|(cut, p)| ask(p, &[], shortest + cut + OUT, CacheScope::Private))
            .collect(),
    );

    let mut b = Bench::new(make(case.buffers));
    let first = b.run(
        (case.cuts.iter().zip(&prompts).enumerate())
            .map(|(key, (cut, p))| ask(p, &[], shortest + cut, keyed(key)))
            .collect(),
    );
    let mut logits = 0;
    let mut paused = Vec::new();
    let left = b.eng.kv().state_snapshots();
    let saved = b.eng.kv().saved_states();
    for (((&cut, prompt), got), uncut) in case.cuts.iter().zip(&prompts).zip(&first).zip(&uncut) {
        let n = shortest + cut;
        same("a cut answer", &got.tokens, &uncut.tokens[..n as usize])?;
        let name = &prompt[..NAME];
        if b.logits(name, prompt_len, n) != plain.logits(name, prompt_len, n) {
            return Err(format!("cut {cut}: the cut answer's logits differ"));
        }
        logits += got.tokens.len();
        let held = [&prompt[..], &got.tokens].concat();
        let end = narrow(held.len());
        let point = |at| {
            let executor = b.eng.executor();
            match executor.stored.get(&(name.to_vec(), at)) {
                Some(&buffer) if left.contains(&(at, buffer, 0)) => Ok(Point {
                    at,
                    buffer,
                    since: executor.step,
                }),
                other => Err(format!("cut {cut}: no snapshot at {at}: {other:?}")),
            }
        };
        paused.push(Paused {
            cut,
            held,
            answer: prompt_len..end,
            asked: point(prompt_boundary(b.eng.executor().spec(), prompt_len))?,
            end: point(boundary(end))?,
        });
    }

    let (taken, evicted) = (b.eng.kv().stripped_states(), b.eng.kv().evictions());
    if taken != 0 {
        return Err("the pool was short before anyone paused".into());
    }
    others(&mut b, vocab)?;
    let whole = |b: &Bench<E>| match b.eng.kv().evictions() == evicted {
        true => Ok(()),
        false => Err("the KV pool was under pressure too: it must be larger".to_owned()),
    };
    whole(&b)?;
    let taken = b.eng.kv().stripped_states();
    if taken <= left.len() as u64 {
        return Err(format!(
            "the state pool was not under pressure: {taken} snapshots taken back during the \
             pause, and the paused conversations had left {}",
            left.len()
        ));
    }

    let mut later = Vec::new();
    for (key, p) in paused.iter().enumerate() {
        let failed = |e| format!("{:?}, cut {}: {e}", case.resume, p.cut);
        let mut next = p.held.clone();
        let spans = [p.answer.clone()];
        let message = Tokens::new(77 + key as u64, vocab).take(MESSAGE);
        if case.resume == Resume::NextTurn {
            next.extend(message);
            let req = ask(&next, &spans, OUT, keyed(key));
            resume(&mut b, &mut plain, case, req, p.end).map_err(failed)?;
            logits += OUT as usize;
            continue;
        }
        let mut req = ask(&next, &spans, OUT, keyed(key));
        req.resumed_prompt_tokens = prompt_len;
        let got = resume(&mut b, &mut plain, case, req, p.end).map_err(failed)?;
        let n = uncut[key].tokens.len() - OUT as usize;
        same("the continued answer", &got, &uncut[key].tokens[n..]).map_err(failed)?;
        logits += OUT as usize;

        // Each cut is one and the other, in the two vocabularies' runs.
        let reasoned = (narrow(key) + vocab).is_multiple_of(2);
        let (mut next, spans, from) = if reasoned {
            (prompts[key].clone(), Vec::new(), p.asked)
        } else {
            next.extend(got);
            let end = narrow(next.len());
            let answer = prompt_len..end;
            let executor = b.eng.executor();
            let from = Point {
                at: boundary(end),
                // A resumed sequence has no name, and this was the last one.
                buffer: executor.stored[&(Vec::new(), boundary(end))],
                since: executor.step,
            };
            (next, vec![answer], from)
        };
        next.extend(message);
        later.push((reasoned, p.cut, ask(&next, &spans, OUT, keyed(key)), from));
    }
    let resumed = paused.len() + later.len();
    // The whole answers' first: each gives up the snapshots behind it, where a turn that goes
    // back to the first prompt adds its own to those of the answer it left, and the pool has
    // no room for that beside everyone's.
    later.sort_by_key(|&(reasoned, ..)| reasoned);
    for (_, cut, req, from) in later {
        resume(&mut b, &mut plain, case, req, from)
            .map_err(|e| format!("the turn after {:?}, cut {cut}: {e}", case.resume))?;
        logits += OUT as usize;
    }
    whole(&b)?;
    let (pressed, free) = (b.eng.executor(), plain.eng.executor());
    Ok(Tally {
        resumed,
        left: left.len(),
        taken,
        saved,
        logits,
        steps: pressed.step + free.step,
        proposed: pressed.proposed + free.proposed,
        accepted: pressed.accepted + free.accepted,
    })
}

/// Runs `req`, which is to go on from the snapshot `from`, and answers what it generated:
/// the tokens and logits of the same request where nothing is cached.
fn resume<E: Executor>(
    b: &mut Bench<E>,
    plain: &mut Bench<E>,
    case: &Case,
    mut req: Request,
    from: Point,
) -> Result<Vec<u32>, String> {
    let wrote = b.eng.executor().written.get(&from.buffer).copied();
    if wrote.is_none_or(|step| step > from.since) {
        return Err(format!(
            "its snapshot was taken back: buffer {} was written again in step {wrote:?}, and \
             held the state at {} after step {}",
            from.buffer, from.at, from.since
        ));
    }
    let whole = ask(
        &req.prompt,
        &req.generated_spans,
        req.max_tokens,
        CacheScope::Private,
    );
    if case.stranger {
        req.cache = keyed(100);
    } else {
        req.required_cached_tokens = from.at;
    }
    let rows = b.eng.executor().rows.len();
    let got = b.run(vec![req]).remove(0);
    if got.finish != FinishReason::Length {
        return Err(format!("the resumed request ended {:?}", got.finish));
    }
    if got.cached != from.at {
        return Err(format!(
            "its prompt was computed again from {}, not resumed at {}",
            got.cached, from.at
        ));
    }
    let rows = &b.eng.executor().rows[rows..];
    let row = rows[0];
    if (row.context_len, row.base_len, row.base) != (from.at, from.at, from.buffer) {
        return Err(format!(
            "the executor began at {row:?}, not from buffer {} at {}",
            from.buffer, from.at
        ));
    }
    if rows.iter().any(|r| r.context_len < from.at) {
        return Err(format!(
            "the executor computed positions before {}",
            from.at
        ));
    }

    let (len, name) = (narrow(whole.prompt.len()), whole.prompt[..NAME].to_vec());
    let want = plain.run(vec![whole]).remove(0);
    same("the resumed answer", &got.tokens, &want.tokens)?;
    // A resumed sequence begins past its name.
    if b.logits(&[], len, OUT) != plain.logits(&name, len, OUT) {
        return Err("the resumed answer's logits differ from the uninterrupted run's".into());
    }
    Ok(got.tokens)
}
