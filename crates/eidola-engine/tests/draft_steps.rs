//! A draft width that follows the load (`ModelSpec::draft_steps`): it follows the number of
//! running sequences and nothing else of them, and changes no reply.

mod common;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use common::{Harness, TestRng, request, salt, sched};
use eidola_engine::engine::{CacheScope, Engine};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec, with_host_tier};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{DraftSteps, ModelSpec};

/// 3 drafts for up to 5 sequences, 1 for up to 12, none past them.
const STEPS: &str = "3:2-5,1:8-12,0";

fn spec(blocks: u32, steps: Option<&str>) -> ModelSpec {
    let geometry = Geometry::default().num_blocks(blocks).slots(32).drafts(3);
    let mut spec = mimo_like_spec(geometry, 6, 10);
    spec.draft_steps = steps.map(|s| DraftSteps::parse(s).unwrap());
    spec
}

/// Keeps the drafts each step asks of its decode rows past position 0.
struct Recording(MockExecutor, Rc<RefCell<Vec<u32>>>);

impl Executor for Recording {
    fn spec(&self) -> &ModelSpec {
        self.0.spec()
    }
    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        let decoding = (step.seqs.iter()).filter(|e| e.num_tokens == 1 && e.context_len > 0);
        *self.1.borrow_mut() = decoding.map(|e| e.num_drafts).collect();
        self.0.execute(step)
    }
}

/// What the requests of a load hold: everything a width must not follow.
#[derive(Clone, Copy, Debug)]
struct Kind {
    agreement: f64,
    longest: u64,
    max_tokens: u64,
    sampled: bool,
}

/// Every step's width is the steps' for the number of sequences running as it began, and
/// of the numbers before it: whether drafts are all kept or none, and whatever the
/// requests' lengths, budgets and sampling.
#[test]
fn the_width_follows_the_number_running_alone() {
    let steps = DraftSteps::parse(STEPS).unwrap();
    let kinds = [0.0, 0.6, 1.0].into_iter().flat_map(|agreement| {
        [(3, 20, false), (90, 60, true)].map(|(longest, max_tokens, sampled)| Kind {
            agreement,
            longest,
            max_tokens,
            sampled,
        })
    });
    for kind in kinds {
        let cfg = MockConfig {
            draft_agreement: kind.agreement,
            ..MockConfig::default()
        };
        let asked = Rc::default();
        let exec = Recording(
            MockExecutor::new(spec(2048, Some(STEPS)), cfg),
            Rc::clone(&asked),
        );
        let mut eng = Engine::new(exec, sched(true)).unwrap();
        let mut rng = TestRng(3);
        let (mut at, mut seen, mut id) = (0, BTreeMap::<u32, u32>::new(), 0);
        for now in 0..600 {
            // A load that rises to 20 sequences and falls to none, three times over.
            let want = [1, 4, 7, 14, 20, 11, 6, 3, 0][now as usize / 22 % 9];
            while eng.unfinished() < want {
                let p = match kind.sampled {
                    true => SamplingParams::new(0.8, 6, 0.9, 0.0, id).unwrap(),
                    false => SamplingParams::greedy(),
                };
                let prompt = rng.var_tokens(2, kind.longest, 32);
                let budget = 1 + rng.below(kind.max_tokens) as u32;
                let scope = CacheScope::Keyed(salt((id % 200) as u8));
                eng.submit(request(id, prompt, p, budget, scope)).unwrap();
                id += 1;
            }
            at = steps.after(at, eng.running() as u32);
            asked.borrow_mut().clear();
            eng.step(now).unwrap();
            assert_eq!(eng.draft_width(), steps.width(at), "{kind:?}: step {now}");
            for &drafts in asked.borrow().iter() {
                assert_eq!(drafts, steps.width(at), "{kind:?}: step {now}");
                *seen.entry(drafts).or_default() += 1;
            }
        }
        assert_eq!(
            eng.stats().preemptions,
            0,
            "the pools hold every row's drafts"
        );
        assert!(
            seen.keys().eq(&[0, 1, 3]) && seen.values().all(|&n| n > 20),
            "{kind:?}: rows by width {seen:?}"
        );
    }
}

/// A load that crosses both steps again and again, over pools too small for it, with and
/// without a host tier, in conversations of two turns: every reply is the one plain
/// decoding gives, among them replies whose width changed as they were made, that were
/// preempted, and that began from a cached prefix.
#[test]
fn replies_do_not_depend_on_the_width_or_its_changes() {
    for host_blocks in [0, 96] {
        for agreement in [0.0, 0.7, 1.0] {
            let cfg = MockConfig {
                draft_agreement: agreement,
                ..MockConfig::default()
            };
            let mut spec = spec(100, Some(STEPS));
            if host_blocks > 0 {
                spec = with_host_tier(spec, host_blocks);
            }
            let mut h = Harness::new(spec, sched(true), cfg);
            let mut rng = TestRng(17);
            let mut asks = BTreeMap::new();
            let mut widths = BTreeMap::<u64, BTreeSet<u32>>::new();
            let mut continued = BTreeSet::new();
            let (mut changes, mut last, mut demoted) = (0, 3, false);
            for now in 0..500u64 {
                h.now = now;
                let want = [2, 9, 18, 24, 6, 1][now as usize / 30 % 6];
                while h.eng.unfinished() < want {
                    let id = asks.len() as u64;
                    let p = match id % 3 {
                        0 => SamplingParams::greedy(),
                        _ => SamplingParams::new(0.8, 6, 0.9, 0.0, 31 * id + 5).unwrap(),
                    };
                    // Every other request is the next turn of the newest conversation
                    // that has ended, the rest begin one.
                    let before = (h.finished.keys().copied())
                        .filter(|b| id % 2 == 1 && *b < 200 && !continued.contains(b))
                        .max();
                    continued.extend(before);
                    let (key, mut prompt) = match before {
                        Some(b) => {
                            let (key, prompt, _, _): &(u8, Vec<u32>, _, _) = &asks[&b];
                            (*key, [&prompt[..], &h.outputs[&b]].concat())
                        }
                        None => (id as u8, Vec::new()),
                    };
                    prompt.extend(rng.var_tokens(3, 12, 32));
                    let budget = 10 + rng.below(30) as u32;
                    asks.insert(id, (key, prompt.clone(), p, budget));
                    h.submit(request(id, prompt, p, budget, CacheScope::Keyed(salt(key))));
                }
                h.step();
                let width = h.eng.draft_width();
                changes += u32::from(width != last);
                last = width;
                demoted |= !h.eng.kv().host_cache_blocks().is_empty();
                for (id, out) in &h.outputs {
                    if !out.is_empty() && !h.finished.contains_key(id) {
                        widths.entry(*id).or_default().insert(width);
                    }
                }
            }
            h.run();
            h.flush();
            for (id, (_, prompt, p, budget)) in &asks {
                let plain = h.expected(prompt, p, *budget, &[]);
                assert_eq!(h.outputs[id], plain, "request {id}, agreement {agreement}");
            }
            let crossed = widths.values().filter(|w| w.len() > 1).count();
            assert!(
                changes > 8 && crossed > 20,
                "{changes} changes, {crossed} replies"
            );
            let s = h.eng.stats();
            assert!(s.preemptions > 0 && s.prefix_hit_tokens > 0, "{s:?}");
            assert_eq!(demoted, host_blocks > 0);
        }
    }
}

/// Steps that do not start at the executor's own width are refused, and a node that does
/// not speculate drafts nothing whatever its steps.
#[test]
fn steps_start_at_the_executors_width() {
    let engine = |steps, speculative| {
        let exec = MockExecutor::new(spec(64, Some(steps)), MockConfig::default());
        Engine::new(exec, sched(speculative))
    };
    let err = engine("2:2-5,0", true).unwrap_err().to_string();
    assert!(
        err.contains("do not start at max_draft_tokens (3)"),
        "{err}"
    );
    assert_eq!(engine(STEPS, true).unwrap().draft_width(), 3);
    assert_eq!(engine(STEPS, false).unwrap().draft_width(), 0);
}
