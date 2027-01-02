//! Which state snapshots the prefix cache gives up when the state pool is full: those no
//! conversation is about to resume from. An idle conversation is then served its next
//! request, and a busy one keeps every hit, in a pool that holds each one's current points;
//! what a request computes never depends on any of it.
//!
//! The harness checks after every step that the reclaim order is the entries' own, and that
//! freed buffers are zeroed (`KvManager::check_invariants`).

mod common;

use common::*;
use eidola_common::engine_protocol::declarable_cached_tokens;
use eidola_engine::engine::{CacheScope, FinishReason, SchedulerConfig};
use eidola_engine::mock::{Geometry, MockConfig, qwen_like_spec, qwen4_like_spec, with_host_tier};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::ModelSpec;

const BS: u32 = 16;
const VOCAB: u32 = 32;
/// Tokens generated per request.
const OUT: u32 = 18;
const SHAPES: [&str; 2] = ["qwen3.8", "qwen4"];

fn keyed(n: usize) -> CacheScope {
    CacheScope::Keyed(salt(n as u8))
}

fn greedy() -> SamplingParams {
    SamplingParams::greedy()
}

/// Qwen3.8's or Qwen4's layout with `buffers` state buffers (one of them padding), `host`
/// more in a host tier, and KV for everything.
fn layout(shape: &str, buffers: u32, host: u32) -> ModelSpec {
    let g = Geometry::default()
        .vocab(VOCAB)
        .block_size(BS)
        .num_blocks(1024)
        .slots(32)
        .drafts(3);
    let spec = match shape {
        "qwen3.8" => qwen_like_spec(g, buffers),
        _ => qwen4_like_spec(g, buffers),
    };
    if host == 0 {
        return spec;
    }
    let mut spec = with_host_tier(spec, 1024);
    spec.state.as_mut().unwrap().host_buffers = host;
    spec
}

/// State buffers that hold what `idle` conversations resume from (a next turn's point and a
/// retry's) and what `running` ones need at once: those two while the next prompt is
/// computed, and the two states it leaves. The prompt a tool loop began with, or a continued
/// answer's (`held`), is one more.
fn floor(idle: u32, running: u32, held: u32) -> u32 {
    1 + idle * (2 + held) + running * (4 + held)
}

fn harness(spec: ModelSpec) -> Harness {
    let config = SchedulerConfig {
        max_batched_tokens: 256,
        max_prefill_chunk: 64,
        ..sched(true)
    };
    Harness::new(spec, config, MockConfig::default())
}

/// Runs one request alone and returns how much of its prompt was cached, its answer held
/// to the reference.
fn ask(h: &mut Harness, id: u64, prompt: &[u32], out: u32, key: usize) -> u32 {
    h.submit(request(id, prompt.to_vec(), greedy(), out, keyed(key)));
    h.run();
    h.flush();
    assert_eq!(h.outputs[&id], h.expected(prompt, &greedy(), out, &[]));
    h.cached[&id]
}

/// Conversation `key`'s prompts over `turns` turns, asked one after another from id `id`.
fn talk(h: &mut Harness, id: u64, key: usize, turns: usize) -> Vec<Vec<u32>> {
    let mut rng = TestRng(9000 + key as u64);
    let mut prompts = vec![rng.tokens(40, VOCAB)];
    for t in 0..turns {
        let id = id + t as u64;
        ask(h, id, &prompts[t], OUT, key);
        prompts.push([&prompts[t][..], &h.outputs[&id], &rng.tokens(40, VOCAB)].concat());
    }
    prompts.pop();
    prompts
}

/// The last block boundary before a prompt's final token.
fn resumable(prompt: &[u32]) -> u32 {
    (prompt.len() as u32 - 1) / BS * BS
}

/// A conversation pauses while others go on turn after turn in a state pool of everyone's
/// current points. Its last answer was cut at the length limit, wherever in a block, and is
/// continued with all of it declared as cached; or it ended, and the next turn declares the
/// last prompt. Neither is refused, and both resume where they would with unlimited memory.
#[test]
fn a_paused_conversation_is_resumed_under_pressure() {
    for shape in SHAPES {
        for cut in 0..BS {
            for continued in [true, false] {
                let mut h = harness(layout(shape, floor(3, 1, 0), 0));
                let prompt = TestRng(7).tokens(300, VOCAB);
                ask(&mut h, 0, &prompt, 230 + cut, 0);
                let mut next = [&prompt[..], &h.outputs[&0]].concat();
                let resumes = resumable(&next);
                let declared = if continued {
                    next.len()
                } else {
                    next.extend(TestRng(8).tokens(40, VOCAB));
                    prompt.len()
                };
                for key in 1..4 {
                    talk(&mut h, 100 * key as u64, key, 5);
                }
                assert!(h.eng.kv().stripped_states() > 0, "{shape}: pressure");
                let mut req = request(60, next.clone(), greedy(), OUT, keyed(0));
                req.required_cached_tokens = declarable_cached_tokens(declared as u64);
                assert!(req.required_cached_tokens > 0);
                h.submit(req);
                h.run();
                h.flush();
                let what = format!("{shape}, cut {cut}, continued {continued}");
                assert_eq!(h.finished[&60], FinishReason::Length, "{what}");
                assert_eq!(h.cached[&60], resumes, "{what}");
                assert_eq!(h.outputs[&60], h.expected(&next, &greedy(), OUT, &[]));
            }
        }
    }
}

/// Conversations that run all at once, `turns` turns each. Returns every answer, and every
/// request's cached length, by conversation and turn.
fn busy(spec: ModelSpec, n: usize, turns: usize) -> (Harness, Vec<(Vec<u32>, u32)>) {
    let mut h = harness(spec);
    let mut rngs: Vec<TestRng> = (0..n).map(|c| TestRng(70 + c as u64)).collect();
    let mut prompts: Vec<Vec<u32>> = rngs.iter_mut().map(|r| r.tokens(40, VOCAB)).collect();
    let mut served = Vec::new();
    for turn in 0..turns {
        let id = |c: usize| (turn * n + c) as u64;
        for (c, prompt) in prompts.iter().enumerate() {
            h.submit(request(id(c), prompt.clone(), greedy(), OUT, keyed(c)));
        }
        h.run();
        for (c, prompt) in prompts.iter_mut().enumerate() {
            let answer = h.outputs[&id(c)].clone();
            prompt.extend(&answer);
            prompt.extend(rngs[c].tokens(40, VOCAB));
            served.push((answer, h.cached[&id(c)]));
        }
    }
    h.flush();
    (h, served)
}

/// Busy conversations keep every hit in a pool of what they need at once. In one that
/// holds only what running needs, where every snapshot is a current point and some must go
/// all the same, every request is still answered, and the same.
#[test]
fn running_conversations_keep_their_hits_and_always_finish() {
    let n = 8;
    for shape in SHAPES {
        let (_, want) = busy(layout(shape, 400, 0), n, 6);
        let (h, got) = busy(layout(shape, floor(0, n as u32, 0), 0), n, 6);
        assert_eq!(got, want, "{shape}");
        assert!(h.eng.kv().stripped_states() > 0, "{shape}: pressure");

        for host in [0, 4] {
            let (h, got) = busy(layout(shape, 1 + 2 * n as u32, host), n, 6);
            let answers = |s: &[(Vec<u32>, u32)]| s.iter().map(|a| a.0.clone()).collect::<Vec<_>>();
            assert_eq!(answers(&got), answers(&want), "{shape}");
            assert!(h.eng.kv().stripped_states() > 0, "{shape}");
        }
    }
}

/// A tool loop's rounds say where its first prompt ended, and the turn after it goes back
/// there. However many rounds pass and whatever the others do, that snapshot is kept;
/// unsaid, it goes like any other the conversation has gone on from.
#[test]
fn a_tool_loop_keeps_the_prompt_its_next_turn_resumes_from() {
    for shape in SHAPES {
        for said in [true, false] {
            let mut h = harness(layout(shape, floor(3, 1, 1), 0));
            let first = TestRng(7).tokens(300, VOCAB);
            ask(&mut h, 0, &first, OUT, 0);
            let mut round = [&first[..], &h.outputs[&0]].concat();
            for id in 1..4 {
                round.extend(TestRng(20 + id).tokens(40, VOCAB));
                let mut req = request(id, round.clone(), greedy(), OUT, keyed(0));
                req.resumed_prompt_tokens = if said { first.len() as u32 } else { 0 };
                h.submit(req);
                h.run();
                round.extend(&h.outputs[&id]);
            }
            for key in 1..4 {
                talk(&mut h, 100 * key as u64, key, 6);
            }
            assert!(h.eng.kv().stripped_states() > 0, "{shape}: pressure");
            let next = [&first[..], &TestRng(30).tokens(40, VOCAB)].concat();
            let mut req = request(60, next, greedy(), OUT, keyed(0));
            req.required_cached_tokens = declarable_cached_tokens(first.len() as u64);
            assert!(req.required_cached_tokens > 0);
            h.submit(req);
            h.run();
            let refused = h.finished[&60] == FinishReason::CachedPrefixMissing;
            assert_eq!(refused, !said, "{shape}");
        }
    }
}

/// However many times an answer is continued, its conversation keeps three snapshots: of the
/// prompt that asked for it, which every continuation names, and the last continuation's two.
/// In a pool of that many the others take neither of those a client goes on from: the next
/// turn of the whole answer, or of that prompt. Unnamed, each continuation leaves one more.
#[test]
fn a_continued_answer_keeps_three_snapshots() {
    for shape in SHAPES {
        for (named, whole) in [(true, true), (true, false), (false, true)] {
            let mut h = harness(layout(shape, floor(3, 1, 1), 0));
            let first = TestRng(7).tokens(300, VOCAB);
            let mut answered = first.clone();
            for id in 0..7 {
                let mut req = request(id, answered.clone(), greedy(), OUT + 1, keyed(0));
                if named && id > 0 {
                    req.resumed_prompt_tokens = first.len() as u32;
                }
                h.submit(req);
                h.run();
                h.flush();
                answered.extend(&h.outputs[&id]);
                let points = h.eng.kv().current_points();
                let want = if named { id.min(1) } else { id };
                assert_eq!(points as u64, 2 + want, "{shape}: {id} continuations");
            }
            if !named {
                continue;
            }
            for key in 1..4 {
                talk(&mut h, 100 * key as u64, key, 6);
            }
            assert!(h.eng.kv().stripped_states() > 0, "{shape}: pressure");
            let from = if whole { &answered } else { &first };
            let next = [&from[..], &TestRng(30).tokens(40, VOCAB)].concat();
            let cached = ask(&mut h, 60, &next, OUT, 0);
            assert_eq!(cached, resumable(from), "{shape}, whole {whole}");
        }
    }
}

/// In a pool too small for everyone's current points, those of the conversations idle for
/// longest go first, and one whose requests name its first prompt is not idle: its snapshot
/// there, which none of them resumes from, outlives those of conversations last served
/// before them. For an answer being continued and for a tool loop's rounds.
#[test]
fn a_named_prompt_outlives_conversations_idle_for_longer() {
    for shape in SHAPES {
        for tools in [false, true] {
            let what = format!("{shape}, tools {tools}");
            // Two fewer than three idle conversations, the named one and a running one need.
            let mut h = harness(layout(shape, floor(3, 1, 0) + 1, 0));
            let first = TestRng(7).tokens(300, VOCAB);
            ask(&mut h, 0, &first, OUT + 1, 0);
            let idle: Vec<_> = (1..4)
                .map(|key| talk(&mut h, 100 * key as u64, key, 1).remove(0))
                .collect();
            assert_eq!(h.eng.kv().stripped_states(), 0, "{what}: all kept so far");
            let mut round = [&first[..], &h.outputs[&0]].concat();
            for id in 1..3 {
                if tools {
                    round.extend(TestRng(20 + id).tokens(40, VOCAB));
                }
                let mut req = request(id, round.clone(), greedy(), OUT + 1, keyed(0));
                req.resumed_prompt_tokens = first.len() as u32;
                h.submit(req);
                h.run();
                h.flush();
                round.extend(&h.outputs[&id]);
            }
            talk(&mut h, 400, 4, 3);
            assert!(h.eng.kv().stripped_states() > 0, "{what}: pressure");

            let next = [&first[..], &TestRng(30).tokens(40, VOCAB)].concat();
            let cached = ask(&mut h, 60, &next, OUT, 0);
            assert_eq!(cached, resumable(&first), "{what}");
            // The conversation idle for longest is the one that made room.
            let again = [&idle[0][..], &TestRng(31).tokens(40, VOCAB)].concat();
            let cached = ask(&mut h, 61, &again, OUT, 1);
            assert!(cached < resumable(&idle[0]), "{what}: {cached}");
        }
    }
}

/// Whatever prompt one key's requests name, and however often, in a pool of everyone's
/// current points no other conversation loses a hit, those with the same prompts included,
/// and no answer changes.
#[test]
fn a_wrong_name_costs_no_other_conversation_a_hit() {
    let n = 4;
    for shape in SHAPES {
        let run = |name: &dyn Fn(usize, usize) -> u32| {
            let mut h = harness(layout(shape, floor(n as u32 - 1, 1, 1), 0));
            // The last two conversations open alike, under their own keys.
            let seed = |c: usize| 70 + c.min(n - 2) as u64;
            let mut rngs: Vec<TestRng> = (0..n).map(|c| TestRng(seed(c))).collect();
            let mut prompts: Vec<_> = rngs.iter_mut().map(|r| r.tokens(40, VOCAB)).collect();
            let mut served = Vec::new();
            for turn in 0..6 {
                for c in 0..n {
                    let id = (turn * n + c) as u64;
                    let mut req = request(id, prompts[c].clone(), greedy(), OUT, keyed(c));
                    if c == n - 1 {
                        req.resumed_prompt_tokens = name(turn, prompts[c].len());
                    }
                    h.submit(req);
                    h.run();
                    h.flush();
                    let answer = h.outputs[&id].clone();
                    assert_eq!(answer, h.expected(&prompts[c], &greedy(), OUT, &[]));
                    prompts[c].extend(answer);
                    prompts[c].extend(rngs[c].tokens(40, VOCAB));
                    if c < n - 1 {
                        served.push(h.cached[&id]);
                    }
                }
            }
            assert!(h.eng.kv().stripped_states() > 0, "{shape}: pressure");
            served
        };
        let want = run(&|_, _| 0);
        assert!(want[n - 1..].iter().all(|&cached| cached > 0), "{shape}");
        let lies: [&dyn Fn(usize, usize) -> u32; 4] = [
            &|_, _| u32::MAX,
            &|_, _| 40,
            &|_, len| len as u32 / 2,
            &|turn, len| (turn * 7919 % len) as u32,
        ];
        for (i, lie) in lies.iter().enumerate() {
            assert_eq!(run(lie), want, "{shape}, lie {i}");
        }
    }
}

/// With a host tier, a snapshot nobody is about to resume from moves there while there is
/// room, and an older message asked again resumes from it; a full host tier gives up those
/// before any current point, and takes no more of them.
#[test]
fn a_host_tier_gives_up_superseded_snapshots_first() {
    for shape in SHAPES {
        let mut h = harness(layout(shape, floor(3, 1, 0), 200));
        let prompts = talk(&mut h, 0, 1, 5);
        for key in 2..5 {
            talk(&mut h, 100 * key as u64, key, 5);
        }
        assert!(h.eng.kv().tier_stats().demoted_blocks > 0, "{shape}");
        assert_eq!(h.eng.kv().stripped_states(), 0, "{shape}: none was lost");
        for (id, turn) in [(50, 1), (51, 3)] {
            let cached = ask(&mut h, id, &prompts[turn], OUT, 1);
            assert_eq!(cached, resumable(&prompts[turn]), "{shape}, turn {turn}");
        }

        // Ten conversations' current points fill the device's buffers and half the host's.
        let mut h = harness(layout(shape, floor(0, 2, 0), 24));
        let talks: Vec<_> = (0..10)
            .map(|key| talk(&mut h, 100 * key as u64, key, 5))
            .collect();
        assert!(
            h.eng.kv().stripped_states() > 0,
            "{shape}: a full host tier"
        );
        for (key, prompts) in talks.iter().enumerate() {
            let last = 100 * key as u64 + 4;
            let held = [&prompts[4][..], &h.outputs[&last]].concat();
            let next = [&held[..], &TestRng(40).tokens(40, VOCAB)].concat();
            let cached = ask(&mut h, 5000 + key as u64, &next, OUT, key);
            assert_eq!(cached, resumable(&held), "{shape}, conversation {key}");
        }
    }
}
