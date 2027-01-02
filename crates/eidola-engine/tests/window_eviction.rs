//! Which window blocks the prefix cache gives up when a sliding-window pool is full: those
//! no conversation is about to resume from. Conversations that go on turn after turn, and
//! tool loops whose next turn goes back to where the loop began, keep every hit they have
//! with unlimited memory in a pool that holds each conversation's current points and little
//! more; what a request computes never depends on any of it.
//!
//! The harness checks after every step that no block a current point needs is marked to go
//! first, and that freed blocks are zeroed (`KvManager::check_invariants`).

mod common;

use std::collections::{HashMap, VecDeque};

use common::*;
use eidola_common::engine_protocol::declarable_cached_tokens;
use eidola_engine::engine::{CacheScope, FinishReason, SchedulerConfig};
use eidola_engine::mock::{
    DecoderChain, Geometry, MockConfig, deepseek_like_spec, mimo_like_spec, with_host_tier,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{AttentionKind, ModelSpec};

const BS: u32 = 16;
const VOCAB: u32 = 32;
/// Tokens generated per request.
const OUT: u32 = 16;
/// The step's tokens, drafts included.
const STEP: u32 = 256;
const SHAPES: [&str; 3] = ["muse", "mimo", "deepseek"];

fn keyed(n: usize) -> CacheScope {
    CacheScope::Keyed(salt(n as u8))
}

fn greedy() -> SamplingParams {
    SamplingParams::greedy()
}

/// A layout with windows, `full` blocks in its full-attention groups and `windows` in its
/// sliding ones: Muse's (a window longer than a turn), MiMo's (the drafter's window twice
/// the target's) or DeepSeek-V4.1's (five groups, the decoder's windows valid only where
/// its chain ran), the last two at their own widths.
fn layout(shape: &str, full: u32, windows: u32) -> ModelSpec {
    let g = Geometry::default()
        .vocab(VOCAB)
        .block_size(BS)
        .num_blocks(full)
        .slots(32)
        .drafts(3);
    let chain = DecoderChain {
        ratio: 2,
        window: 128,
        depth: 3,
    };
    let mut spec = match shape {
        "muse" => mimo_like_spec(g, 192, 192),
        "mimo" => mimo_like_spec(g, 128, 256),
        _ => deepseek_like_spec(g, chain),
    };
    for g in &mut spec.kv_groups {
        if g.attention != AttentionKind::Full {
            g.num_blocks = windows;
        }
    }
    spec
}

/// The blocks before a boundary that a hit there needs, in the widest sliding group.
fn window_blocks(spec: &ModelSpec) -> u32 {
    let widths = spec.kv_groups.iter().map(|g| match g.attention {
        AttentionKind::Full => 0,
        AttentionKind::Sliding { window } => (window - 1).div_ceil(BS),
    });
    widths.max().unwrap()
}

/// Window blocks that hold `n` conversations' current points, whatever runs at once:
/// `windows` whole windows each, the blocks one answer spans, those of the `new` tokens its
/// next prompt adds, which are computed while the points before them are still current (no
/// more than a window of them stays), and a step's.
fn floor(shape: &str, n: u32, windows: u32, new: u32) -> u32 {
    let w = window_blocks(&layout(shape, 64, 64));
    let answer = OUT.div_ceil(BS) + 1;
    1 + n * (windows * w + answer + (new.div_ceil(BS) + 1).min(w + 1)) + STEP.div_ceil(BS)
}

fn schedule() -> SchedulerConfig {
    SchedulerConfig {
        max_batched_tokens: STEP,
        max_prefill_chunk: 64,
        ..sched(true)
    }
}

/// What a conversation sends next.
struct Turn {
    prompt: Vec<u32>,
    required: u32,
    resumed: u32,
}

struct Served {
    h: Harness,
    prompts: HashMap<u64, (usize, Vec<u32>)>,
    refused: u32,
    /// The most current points the cache held at once.
    points: usize,
}

/// Runs `n` conversations at once, each sending its next request as soon as its last one
/// ends: `next(conversation, requests answered, last prompt, last answer)`. A request
/// refused for its declared prefix is sent again without one.
fn converse(
    spec: ModelSpec,
    n: usize,
    mut next: impl FnMut(usize, usize, &[u32], &[u32]) -> Option<Turn>,
) -> Served {
    let mut h = Harness::new(spec, schedule(), MockConfig::default());
    let mut queue: VecDeque<(usize, usize, Turn)> = (0..n)
        .filter_map(|c| Some((c, 0, next(c, 0, &[], &[])?)))
        .collect();
    let mut live = HashMap::new();
    let mut prompts = HashMap::new();
    let (mut id, mut refused, mut points) = (0, 0, 0);
    while !queue.is_empty() || !live.is_empty() {
        while let Some((c, k, turn)) = queue.pop_front() {
            let mut req = request(id, turn.prompt.clone(), greedy(), OUT, keyed(c));
            req.required_cached_tokens = turn.required;
            req.resumed_prompt_tokens = turn.resumed;
            h.submit(req);
            prompts.insert(id, (c, turn.prompt.clone()));
            live.insert(id, (c, k, turn));
            id += 1;
        }
        h.step();
        h.now += 1;
        points = points.max(h.eng.kv().current_points());
        let mut done: Vec<u64> = (live.keys().copied())
            .filter(|id| h.finished.contains_key(id))
            .collect();
        done.sort_unstable();
        for id in done {
            let (c, k, mut turn) = live.remove(&id).unwrap();
            if h.finished[&id] == FinishReason::CachedPrefixMissing {
                refused += 1;
                prompts.remove(&id);
                turn.required = 0;
                queue.push_front((c, k, turn));
                continue;
            }
            assert_eq!(h.finished[&id], FinishReason::Length);
            if let Some(turn) = next(c, k + 1, &turn.prompt, &h.outputs[&id]) {
                queue.push_front((c, k + 1, turn));
            }
        }
    }
    h.flush();
    Served {
        h,
        prompts,
        refused,
        points,
    }
}

impl Served {
    /// Prompt positions found in the cache, by conversation.
    fn hits(&self) -> Vec<u32> {
        let n = self.prompts.values().map(|(c, _)| c + 1).max().unwrap();
        let mut hits = vec![0; n];
        for (id, (c, _)) in &self.prompts {
            hits[*c] += self.h.cached[id];
        }
        hits
    }

    /// Every answer, by the prompt it answers.
    fn answers(&self) -> HashMap<&[u32], &[u32]> {
        (self.prompts.iter())
            .map(|(id, (_, p))| (&p[..], &self.h.outputs[id][..]))
            .collect()
    }

    /// The longest prompt's answer is the reference model's.
    fn check_longest(&self) {
        let (id, (_, prompt)) = (self.prompts.iter())
            .max_by_key(|(id, (_, p))| (p.len(), **id))
            .unwrap();
        assert_eq!(
            self.h.outputs[id],
            self.h.expected(prompt, &greedy(), OUT, &[])
        );
    }

    fn stripped(&self) -> u64 {
        self.h.eng.kv().stripped_windows()
    }
}

/// Conversations of `turns` turns, each 112 tokens longer than the last.
fn chat(turns: usize) -> impl FnMut(usize, usize, &[u32], &[u32]) -> Option<Turn> {
    move |c, k, prompt, answer| {
        let new = TestRng((c * 1000 + k) as u64).tokens(112 - answer.len(), VOCAB);
        (k < turns).then(|| Turn {
            prompt: [prompt, answer, &new].concat(),
            required: 0,
            resumed: 0,
        })
    }
}

/// Conversations that each leave a window at every turn, in a window pool that holds the
/// points their next turns resume from and not those behind them: every turn hits what it
/// would with unlimited memory, and no entry is evicted. Each turn adds less than a window,
/// so the windows they leave cover the conversations whole, which the pool cannot hold.
/// In half that pool hits are lost, and no answer changes.
#[test]
fn conversations_keep_their_hits_in_a_pool_of_their_current_windows() {
    let n = 12;
    for shape in SHAPES {
        let want = converse(layout(shape, 1024, 1024), n, chat(7));
        assert_eq!(want.stripped(), 0, "{shape}: room for all");
        want.check_longest();
        let bound = floor(shape, n as u32, 1, 112);
        let spec = layout(shape, 1024, bound);
        let held = (spec.kv_groups.iter().zip(want.h.eng.kv().pool_usage()))
            .filter(|(g, _)| g.attention != AttentionKind::Full)
            .map(|(_, u)| u.idle as u32)
            .max();
        assert!(held > Some(bound * 5 / 4), "{shape}: {held:?} in {bound}");

        let got = converse(spec, n, chat(7));
        assert_eq!(got.hits(), want.hits(), "{shape}");
        assert_eq!(got.answers(), want.answers(), "{shape}");
        assert_eq!(got.h.eng.kv().evictions(), 0, "{shape}");
        assert!(got.stripped() > 0, "{shape}");

        let got = converse(layout(shape, 1024, bound / 2), n, chat(7));
        assert!(got.hits() < want.hits(), "{shape}");
        assert_eq!(got.answers(), want.answers(), "{shape}");
    }
}

/// Where a turn after a tool loop goes on from.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    /// The loop's first prompt: what the rounds reasoned is left out, by the client or by
    /// the model's template.
    First,
    /// The loop's last answer: everything is sent again and rendered.
    Last,
}

/// Turns of a tool loop: three requests after the turn's first, each going on from the last
/// one's answer. Each request declares as cached what a client may. `hint`: each round says
/// where the turn's first prompt ended.
fn tool_turns(
    turns: usize,
    from: Next,
    hint: bool,
) -> impl FnMut(usize, usize, &[u32], &[u32]) -> Option<Turn> {
    let mut first: HashMap<usize, Vec<u32>> = HashMap::new();
    move |c, k, prompt, answer| {
        if k >= turns * 4 {
            return None;
        }
        let mut rng = TestRng((c * 1000 + k) as u64);
        let begins = k % 4 == 0;
        let held = match from {
            Next::First if begins => first.remove(&c).unwrap_or_default(),
            _ => [prompt, answer].concat(),
        };
        let prompt = [&held[..], &rng.tokens(208, VOCAB)].concat();
        if begins {
            first.insert(c, prompt.clone());
        }
        Some(Turn {
            prompt,
            required: declarable_cached_tokens(held.len() as u64),
            resumed: if hint && !begins {
                first[&c].len() as u32
            } else {
                0
            },
        })
    }
}

/// A turn's tool loop runs several windows past the prompt the next turn goes on from.
/// Where each round says so, a pool with one window more for each conversation refuses no
/// declared prefix, of a round or of a next turn, and the same pool serves callers that
/// send everything again. Unsaid, next turns are refused: nothing else tells the engine
/// that the point is not one of a conversation that has gone on.
#[test]
fn a_tool_loop_keeps_the_prompt_its_next_turn_resumes_from() {
    let n = 5;
    for shape in SHAPES {
        let spec = layout(shape, 1024, floor(shape, n as u32, 2, 208));
        for from in [Next::First, Next::Last] {
            let want = converse(layout(shape, 1024, 1024), n, tool_turns(3, from, true));
            assert_eq!((want.refused, want.stripped()), (0, 0), "{shape}");
            want.check_longest();
            let got = converse(spec.clone(), n, tool_turns(3, from, true));
            assert_eq!(got.refused, 0, "{shape}");
            // A next turn may hit a block past the point while every window is there.
            for (got, want) in got.hits().iter().zip(want.hits()) {
                assert!(got + 2 * BS >= want, "{shape}: {got} of {want}");
            }
            assert_eq!(got.answers(), want.answers(), "{shape}");
            assert!(got.stripped() > 0, "{shape}: a real squeeze");

            let unsaid = converse(spec.clone(), n, tool_turns(3, from, false));
            assert_eq!(unsaid.refused > 0, from == Next::First, "{shape}");
            assert_eq!(unsaid.answers(), want.answers(), "{shape}");
        }
    }
}

/// What a request says of a later one is the client's word. Whatever it says, a lineage
/// keeps at most three points on a line of conversation (the one named, and a request's
/// own two; while the next request runs, the one it names as well), no other lineage loses a hit, and no answer changes: a length past the
/// prompt, another with every request, and a prompt sent over and over naming each of its
/// boundaries in turn.
#[test]
fn a_wrong_resume_point_costs_only_its_own_lineage() {
    let n = 8;
    let plain = || chat(7);
    for shape in SHAPES {
        let spec = layout(shape, 1024, floor(shape, n as u32, 1, 112));
        let want = converse(spec.clone(), n, plain());
        assert!(want.stripped() > 0, "{shape}: a real squeeze");
        let lies: [&dyn Fn(usize, usize) -> u32; 3] = [
            &|_, _| u32::MAX,
            &|k, len| (k * 7919 % len) as u32,
            &|_, len| len as u32 / 2,
        ];
        for lie in lies {
            let mut chat = plain();
            let got = converse(spec.clone(), n, |c, k, prompt, answer| {
                let mut turn = chat(c, k, prompt, answer)?;
                if c == 0 {
                    turn.resumed = lie(k, turn.prompt.len());
                }
                Some(turn)
            });
            assert_eq!(got.hits()[1..], want.hits()[1..], "{shape}");
            assert_eq!(got.answers(), want.answers(), "{shape}");
            assert!(got.points <= 4 * n, "{shape}: {} points", got.points);
        }
        // Every lineage names one.
        let mut chat = plain();
        let got = converse(spec, n, |c, k, prompt, answer| {
            let mut turn = chat(c, k, prompt, answer)?;
            turn.resumed = (k * 7919 % turn.prompt.len()) as u32;
            Some(turn)
        });
        assert_eq!(got.answers(), want.answers(), "{shape}");
        assert!(got.points <= 4 * n, "{shape}: {} points", got.points);

        // One prompt, cached whole, so that no request retains a point of its own.
        let mut h = Harness::new(layout(shape, 1024, 256), schedule(), MockConfig::default());
        let prompt = TestRng(3).tokens(600, VOCAB);
        for id in 0..40 {
            let mut req = request(id, prompt.clone(), greedy(), OUT, keyed(1));
            req.resumed_prompt_tokens = 1 + (id as u32 + 1) * 14;
            h.submit(req);
            h.run();
            let points = h.eng.kv().current_points();
            assert!(points <= 3, "{shape}: request {id} leaves {points}");
        }
    }
}

/// However many times an answer is continued, its conversation keeps three points: of the
/// prompt that asked for it, which every continuation names, and the last continuation's two.
#[test]
fn a_continued_answer_keeps_three_points() {
    for shape in SHAPES {
        let mut h = Harness::new(layout(shape, 1024, 256), schedule(), MockConfig::default());
        let first = TestRng(5).tokens(600, VOCAB);
        let mut answered = first.clone();
        for id in 0..7 {
            let mut req = request(id, answered.clone(), greedy(), OUT + 1, keyed(1));
            req.resumed_prompt_tokens = if id > 0 { first.len() as u32 } else { 0 };
            h.submit(req);
            h.run();
            answered.extend(&h.outputs[&id]);
            let points = h.eng.kv().current_points();
            assert_eq!(points as u64, 2 + id.min(1), "{shape}: {id} continuations");
        }
        let next = [&first[..], &TestRng(6).tokens(40, VOCAB)].concat();
        let cached = ask(&mut h, 60, &next, 1);
        assert_eq!(cached, (first.len() as u32 - 1) / BS * BS, "{shape}");
    }
}

/// As the pool shrinks below everyone's current points, the first hit lost is that of the
/// conversation idle for longest, not that of one whose requests name its first prompt,
/// although nothing resumes from there and its window was left before the others'.
#[test]
fn a_named_prompt_outlives_conversations_idle_for_longer() {
    for shape in SHAPES {
        let w = window_blocks(&layout(shape, 64, 64));
        // Whether a next turn from the named prompt, and one of the longest idle
        // conversation, resume where they would with room for all.
        let kept = |windows: u32| {
            let mut h = Harness::new(
                layout(shape, 1024, windows),
                schedule(),
                MockConfig::default(),
            );
            let first = TestRng(7).tokens(300, VOCAB);
            ask(&mut h, 0, &first, 0);
            let idle: Vec<_> = (1..4)
                .map(|key| talk(&mut h, 100 * key as u64, key, 2).remove(1))
                .collect();
            let mut round = [&first[..], &h.outputs[&0]].concat();
            for id in 1..4 {
                round.extend(TestRng(20 + id).tokens(200, VOCAB));
                let mut req = request(id, round.clone(), greedy(), OUT, keyed(0));
                req.resumed_prompt_tokens = first.len() as u32;
                h.submit(req);
                h.run();
                round.extend(&h.outputs[&id]);
            }
            talk(&mut h, 400, 4, 3);
            let next = |from: &[u32]| [from, &TestRng(30).tokens(40, VOCAB)].concat();
            let named = ask(&mut h, 60, &next(&first), 0) >= resumable(&first);
            (
                named,
                ask(&mut h, 61, &next(&idle[0]), 1) >= resumable(&idle[0]),
            )
        };
        let mut windows = 16 * w;
        assert_eq!(kept(windows), (true, true), "{shape}: room for all");
        let lost = loop {
            windows -= 8;
            let kept = kept(windows);
            if kept != (true, true) {
                break kept;
            }
        };
        assert_eq!(lost, (true, false), "{shape}, {windows} blocks");
    }
}

/// Runs one request alone and returns how much of its prompt was cached, its answer held
/// to the reference.
fn ask(h: &mut Harness, id: u64, prompt: &[u32], key: usize) -> u32 {
    h.submit(request(id, prompt.to_vec(), greedy(), OUT, keyed(key)));
    h.run();
    h.flush();
    assert_eq!(h.outputs[&id], h.expected(prompt, &greedy(), OUT, &[]));
    h.cached[&id]
}

/// Conversation `key`'s prompts over `turns` turns, asked one after another from id `id`.
fn talk(h: &mut Harness, id: u64, key: usize, turns: usize) -> Vec<Vec<u32>> {
    let mut rng = TestRng(9000 + key as u64);
    let mut prompts = vec![rng.tokens(200, VOCAB)];
    for t in 0..turns {
        let id = id + t as u64;
        ask(h, id, &prompts[t], key);
        prompts.push([&prompts[t][..], &h.outputs[&id], &rng.tokens(150, VOCAB)].concat());
    }
    prompts.pop();
    prompts
}

/// The last block boundary before a prompt's final token.
fn resumable(prompt: &[u32]) -> u32 {
    (prompt.len() as u32 - 1) / BS * BS
}

/// An older message asked again, or edited, resumes from the point before it while there is
/// room. Under pressure those points go first: the older message is computed again, while a
/// retry of the newest still resumes where it did. What the edit branches from is then kept
/// like any other point, and what is marked expires like everything else.
#[test]
fn an_older_message_is_computed_again_only_under_pressure() {
    for shape in SHAPES {
        let windows = floor(shape, 4, 1, 150);
        let mut h = Harness::new(
            layout(shape, 1024, windows),
            schedule(),
            MockConfig::default(),
        );
        let prompts = talk(&mut h, 0, 1, 5);
        // The edit's message differs from the original's in its first token.
        let edited = |turn: usize| {
            let kept = prompts[turn - 1].len() + OUT as usize;
            let mut p = prompts[turn].clone();
            p[kept] = (p[kept] + 1) % VOCAB;
            (p, kept as u32)
        };
        assert_eq!(h.eng.kv().stripped_windows(), 0, "{shape}: room so far");
        let retried = ask(&mut h, 50, &prompts[1], 1);
        assert_eq!(retried, resumable(&prompts[1]), "{shape}");
        let (edit, kept) = edited(2);
        assert!(ask(&mut h, 51, &edit, 1) > kept - 2 * BS, "{shape}");

        let (edit, kept) = edited(3);
        for key in 2..5 {
            talk(&mut h, 100 * key as u64, key, 4);
        }
        assert!(h.eng.kv().stripped_windows() > 0, "{shape}: pressure");
        assert_eq!(h.eng.kv().evictions(), 0, "{shape}: nothing else went");
        let newest = prompts.last().unwrap();
        assert_eq!(ask(&mut h, 60, newest, 1), resumable(newest), "{shape}");
        assert!(ask(&mut h, 61, &edit, 1) < kept - 2 * BS, "{shape}");
        assert!(ask(&mut h, 62, &edit, 1) > kept - 2 * BS, "{shape}");

        h.now += h.eng.kv().policy().idle_ttl_ms + 1;
        h.submit(request(63, vec![1, 2, 3], greedy(), 1, keyed(99)));
        h.run();
        h.flush();
        assert!(h.eng.kv().cache_blocks().is_empty(), "{shape}");
    }
}

/// With room in the host tier, a superseded window the device gives up moves there, and an
/// older message asked again under pressure resumes from its point all the same. So does a
/// request whose longest hit the device has no room to take back: it falls back to such a
/// point instead of starting over.
#[test]
fn a_host_tier_keeps_the_windows_the_device_gives_up() {
    for shape in SHAPES {
        let spec = with_host_tier(layout(shape, 1024, floor(shape, 4, 1, 150)), 1024);
        let mut h = Harness::new(spec, schedule(), MockConfig::default());
        let prompts = talk(&mut h, 0, 1, 5);
        for key in 2..5 {
            talk(&mut h, 100 * key as u64, key, 5);
        }
        let tier = h.eng.kv().tier_stats();
        assert!(tier.demoted_blocks > 0, "{shape}: pressure");
        assert_eq!(tier.demoted_entries, 0, "{shape}: windows alone moved");
        assert_eq!(h.eng.kv().stripped_windows(), 0, "{shape}: none was lost");
        for (id, turn) in [(50, 1), (51, 3)] {
            let cached = ask(&mut h, id, &prompts[turn], 1);
            assert_eq!(cached, resumable(&prompts[turn]), "{shape}, turn {turn}");
        }
    }
}

/// An answer cut at its length limit is continued later: a request whose prompt is the last
/// one and the answer so far, all of it declared as cached. Wherever in a block it was cut,
/// and however long the other conversations pushed on the window pool meanwhile, the
/// continuation is not refused: the end of the answer is its conversation's newest point,
/// and the others' older ones go before it.
#[test]
fn a_cut_answer_is_continued_from_its_end_under_pressure() {
    for shape in SHAPES {
        for cut in 0..BS {
            let mut h = Harness::new(
                layout(shape, 1024, floor(shape, 4, 1, 150)),
                schedule(),
                MockConfig::default(),
            );
            let mut held = talk(&mut h, 0, 1, 2).pop().unwrap();
            held.extend(&h.outputs[&1]);
            held.extend(TestRng(7).tokens(60, VOCAB));
            h.submit(request(50, held.clone(), greedy(), 40 + cut, keyed(1)));
            h.run();
            assert_eq!(h.finished[&50], FinishReason::Length);
            held.extend(&h.outputs[&50]);

            for key in 2..5 {
                talk(&mut h, 100 * key as u64, key, 5);
            }
            assert!(h.eng.kv().stripped_windows() > 0, "{shape}: pressure");
            let mut next = request(60, held.clone(), greedy(), OUT, keyed(1));
            next.required_cached_tokens = declarable_cached_tokens(held.len() as u64);
            h.submit(next);
            h.run();
            h.flush();
            assert_eq!(h.finished[&60], FinishReason::Length, "{shape}, cut {cut}");
            assert_eq!(h.cached[&60], resumable(&held), "{shape}, cut {cut}");
            assert_eq!(h.outputs[&60], h.expected(&held, &greedy(), OUT, &[]));
        }
    }
}

/// Conversations under one key that begin with the same long prompt and part after it: the
/// window where they part is kept for the next of them, however far each has gone on and
/// whatever the pressure of their own older points.
#[test]
fn a_shared_prefix_keeps_its_window_under_pressure() {
    let n = 4;
    for shape in SHAPES {
        let windows = floor(shape, n + 1, 1, 100);
        let mut h = Harness::new(
            layout(shape, 1024, windows),
            schedule(),
            MockConfig::default(),
        );
        let mut rng = TestRng(5);
        let shared = rng.tokens(40 * BS as usize, VOCAB);
        let mut talks: Vec<Vec<u32>> = (0..n)
            .map(|i| [&shared[..], &[i], &rng.tokens(99, VOCAB)].concat())
            .collect();
        let mut id = 0;
        for turn in 0..6 {
            for (i, prompt) in talks.iter_mut().enumerate() {
                let cached = ask(&mut h, id, prompt, 1) as usize;
                // The first computes the prefix, and the second the window where it parts.
                if turn > 0 {
                    assert!(cached >= prompt.len() - 100 - BS as usize, "{shape}");
                } else if i > 1 {
                    assert_eq!(cached, shared.len(), "{shape}");
                }
                prompt.extend(&h.outputs[&id]);
                prompt.extend(rng.tokens(100, VOCAB));
                id += 1;
            }
        }
        assert!(h.eng.kv().stripped_windows() > 0, "{shape}: pressure");
        let another = [&shared[..], &[n], &rng.tokens(99, VOCAB)].concat();
        let cached = ask(&mut h, id, &another, 1) as usize;
        assert_eq!(cached, shared.len(), "{shape}");
    }
}

/// With a host tier the superseded windows go before anything is moved to it, and where
/// the host's own window pool is the full one, before any entry is dropped from it: every
/// turn still hits what it would with room there.
#[test]
fn superseded_windows_go_first_from_both_tiers() {
    let n = 12;
    for shape in SHAPES {
        let want = converse(layout(shape, 1024, 1024), n, chat(7));
        let bound = floor(shape, n as u32, 1, 112);
        let spec = with_host_tier(layout(shape, 1024, bound), 1024);
        let got = converse(spec, n, chat(7));
        assert_eq!(got.hits(), want.hits(), "{shape}");
        assert_eq!(got.h.eng.kv().tier_stats().demoted_entries, 0, "{shape}");

        // The full-attention pools are what runs out, so entries move with their windows.
        let moved = |host_windows| {
            let mut spec = with_host_tier(layout(shape, 400, 1024), 1024);
            for g in &mut spec.kv_groups {
                if g.attention != AttentionKind::Full {
                    g.host_blocks = host_windows;
                }
            }
            converse(spec, n, chat(7))
        };
        let (roomy, tight) = (moved(1024), moved(bound));
        let drops = |s: &Served| s.h.eng.kv().tier_stats().host_drops;
        assert!(drops(&roomy) == 0 && drops(&tight) > 0, "{shape}");
        assert_eq!(tight.hits(), roomy.hits(), "{shape}");
        assert_eq!(tight.answers(), want.answers(), "{shape}");
    }
}

/// Full-attention pools too small for the running conversations preempt them, in window
/// pools under pressure of their own: every answer is the one unlimited memory gives.
#[test]
fn preempted_conversations_answer_the_same() {
    let n = 8;
    for shape in SHAPES {
        let want = converse(layout(shape, 1024, 1024), n, chat(6));
        for host in [0, 256] {
            let mut spec = layout(shape, 90, floor(shape, 2, 1, 112));
            if host > 0 {
                spec = with_host_tier(spec, host);
            }
            let got = converse(spec, n, chat(6));
            assert!(got.h.eng.stats().preemptions > 0, "{shape}");
            assert!(got.stripped() > 0, "{shape}");
            assert_eq!(got.answers(), want.answers(), "{shape}");
        }
    }
}
