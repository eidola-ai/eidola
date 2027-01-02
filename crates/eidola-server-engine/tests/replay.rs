//! The `replay` of an answer (`eidola_server_engine::replay`), in every format and with
//! no engine: sampled ids read by the node's decoder into items, checked, and sent back
//! through the node's own parse and rendering.

mod common;

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{DEEPSEEK, DevModel, MIMO, MUSE, QWEN, QWEN4, QWEN35};
use eidola_common::items::events::Replay;
use eidola_common::items::{Item, Request, prompt_tokens};
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::FinishReason;
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::replay::Codec as _;
use eidola_server_engine::items::{self, Answer};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::pipeline::{self, Decoder};
use eidola_server_engine::replay::{Checked, SentBack};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestCaseError, TestRunner};
use serde_json::{Value, json};

const MODELS: [&DevModel; 6] = [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4, &MUSE];

fn bytes_of(model: &LoadedModel, id: u32) -> Option<(Vec<u8>, bool)> {
    let token = match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.token(id),
        Codec::Qwen4(tokenizer) => tokenizer.token(id),
    };
    token.map(|(bytes, added)| (bytes.to_vec(), added))
}

fn ordinary(model: &LoadedModel, bytes: &[u8]) -> Option<u32> {
    match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.ordinary_token(bytes),
        Codec::Qwen4(tokenizer) => tokenizer.ordinary_token(bytes),
    }
}

/// The ids of `text`, its added tokens theirs.
fn encode(model: &LoadedModel, text: &str) -> Vec<u32> {
    match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.encode(text).unwrap(),
        Codec::Qwen4(tokenizer) => tokenizer.encode_with_specials(text).unwrap(),
    }
}

fn eos(model: &LoadedModel) -> Vec<u32> {
    match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => {
            tokenizer.eos_token_ids().to_vec()
        }
        Codec::Qwen4(tokenizer) => tokenizer.eos_token_ids().to_vec(),
    }
}

fn prepare(model: &LoadedModel, body: &Value) -> Option<(pipeline::Prepared, items::AnswerOf)> {
    let (request, answer) = items::parse_request(body.to_string().as_bytes(), "m").ok()?;
    let prepared = pipeline::prepare(model, &SaltDeriver::new(), 1 << 24, 1, request).ok()?;
    Some((prepared, answer))
}

/// What the node makes of an answer generated as `sampled`.
struct Checkable {
    prompt: Vec<u32>,
    items: Vec<Item>,
    checked: Checked,
    /// As the node checks it: to be continued where it says it can be.
    sent_back: SentBack,
}

fn read(model: &Arc<LoadedModel>, asked: &Value, sampled: &[u32]) -> Option<Checkable> {
    let (prepared, answer) = prepare(model, asked).unwrap();
    let prompt = prepared.request.prompt;
    let mut decoder = Decoder::new(model.clone(), prepared.output, Vec::new(), "c".into())
        .resuming(prepared.resumed);
    let mut checked = Checked::new(model, answer, &prompt).unwrap();
    checked.sampled(sampled);
    let (mut answer, mut events) = (Answer::default(), Vec::new());
    answer.open(&mut decoder, &mut events);
    let mut sent_back = SentBack::Ended;
    for (at, id) in sampled.iter().enumerate() {
        let ends = (at + 1 == sampled.len()).then(|| {
            if eos(model).contains(id) {
                FinishReason::Stop
            } else {
                FinishReason::Length
            }
        });
        let step = (answer.read(&mut decoder, &[*id], ends, &mut events)).unwrap();
        if at + 1 < sampled.len() && step.finish.is_some() {
            return None;
        }
        if step.continuable == Some(true) {
            sent_back = SentBack::ToContinue;
        }
    }
    answer.finish(&mut events);
    Some(Checkable {
        prompt,
        items: answer.into_items(),
        checked,
        sent_back,
    })
}

fn asked() -> Value {
    json!({
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": "What of the weather?"}],
        "tools": [{"type": "function", "name": "weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "reasoning_effort": "high",
    })
}

/// `asked` with `items` as its answer, their lengths where `replay` has them, and what
/// follows it: each call's result, or the user.
fn next(asked: &Value, items: &[Item], replay: Option<&Replay>) -> Value {
    let mut next = asked.clone();
    let input = next["input"].as_array_mut().unwrap();
    for (at, item) in items.iter().enumerate() {
        let mut item = serde_json::to_value(item).unwrap();
        if let Some(tokens) = replay.and_then(|replay| replay.tokens[at].as_ref()) {
            item["tokens"] = tokens.as_str().into();
        }
        input.push(item);
    }
    let calls: Vec<Value> = items
        .iter()
        .filter_map(|item| match item {
            Item::FunctionCall { call_id, .. } => {
                Some(json!({"type": "function_call_output", "call_id": call_id, "output": "sun"}))
            }
            _ => None,
        })
        .collect();
    if calls.is_empty() {
        input.push(json!({"type": "message", "role": "user", "content": "Go on."}));
    }
    input.extend(calls);
    next
}

/// `asked` with `items` as the answer it goes on with, their lengths where `replay` has
/// them.
fn continuing(asked: &Value, items: &[Item], replay: Option<&Replay>) -> Value {
    let mut next = next(asked, items, replay);
    let input = next["input"].as_array_mut().unwrap();
    let asked = asked["input"].as_array().unwrap().len();
    input.truncate(asked + items.len());
    if !matches!(items.last(), Some(Item::Unfinished { .. })) {
        input.last_mut().unwrap()["status"] = "incomplete".into();
    }
    next
}

/// The ids `model` writes `reasoning`, `content` and two calls in, as its format does.
fn canonical(model: &LoadedModel, asked: &Value, reasoning: &str, content: &str) -> Vec<u32> {
    let call = |id: &str, city: &str| {
        json!({"type": "function_call", "call_id": id, "name": "weather",
            "arguments": json!({"city": city}).to_string()})
    };
    let before = prepare(model, asked).unwrap().0.request.prompt;
    let mut whole = asked.clone();
    whole["input"].as_array_mut().unwrap().extend([
        json!({"type": "reasoning", "content": reasoning}),
        json!({"type": "message", "role": "assistant", "content": content}),
        call("a", "Zürich"),
        call("b", "東京"),
        json!({"type": "function_call_output", "call_id": "a", "output": "sun"}),
        json!({"type": "function_call_output", "call_id": "b", "output": "rain"}),
    ]);
    let whole = prepare(model, &whole).unwrap().0.request.prompt;
    let turn = whole.strip_prefix(&before[..]).unwrap();
    let end = turn.iter().position(|id| eos(model).contains(id)).unwrap();
    turn[..=end].to_vec()
}

/// A change to an answer, at a place in it given as a share of its length.
#[derive(Clone, Debug)]
enum Edit {
    /// The token there as its bytes.
    Bytes(u16),
    /// The two there as their bytes' other splits, where the vocabulary has any.
    Rejoin(u16, usize),
    /// Text put in there.
    Text(u16, &'static str),
    /// The token there left out.
    Drop(u16),
    /// The answer cut there.
    Cut(u16),
}

const TEXTS: &[&str] = &[
    "a",
    " ",
    "\n\n",
    "  \n",
    "cafe\u{301}",
    "\u{1f469}\u{200d}\u{1f680}",
    "{\"a\": 1}",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "::",
    "<|eom|>",
    "<|start|>assistant to=user<|message|>",
];

fn edit() -> impl Strategy<Value = Edit> {
    prop_oneof![
        6 => any::<u16>().prop_map(Edit::Bytes),
        4 => (any::<u16>(), 1..8usize).prop_map(|(at, split)| Edit::Rejoin(at, split)),
        3 => (any::<u16>(), prop::sample::select(TEXTS)).prop_map(|(at, text)| Edit::Text(at, text)),
        1 => any::<u16>().prop_map(Edit::Drop),
        1 => any::<u16>().prop_map(Edit::Cut),
    ]
}

fn apply(model: &LoadedModel, ids: &mut Vec<u32>, edit: &Edit) -> ControlFlow<()> {
    let place =
        |at: u16| usize::from(at) * ids.len().saturating_sub(1) / (1 + usize::from(u16::MAX));
    let plain = |id: u32| match bytes_of(model, id) {
        Some((bytes, false)) => Some(bytes),
        _ => None,
    };
    let as_bytes = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .iter()
            .map(|b| ordinary(model, &[*b]).unwrap())
            .collect()
    };
    match edit {
        Edit::Bytes(at) => {
            let at = place(*at);
            if let Some(bytes) = ids.get(at).and_then(|id| plain(*id)) {
                ids.splice(at..=at, as_bytes(&bytes));
            }
        }
        Edit::Rejoin(at, split) => {
            let at = place(*at);
            let (Some(a), Some(b)) = (
                ids.get(at).and_then(|id| plain(*id)),
                ids.get(at + 1).and_then(|id| plain(*id)),
            ) else {
                return ControlFlow::Continue(());
            };
            let both = [a, b].concat();
            let (head, tail) = both.split_at((*split).min(both.len()));
            let part = |bytes: &[u8]| match ordinary(model, bytes) {
                Some(id) => vec![id],
                None => as_bytes(bytes),
            };
            ids.splice(at..=at + 1, [part(head), part(tail)].concat());
        }
        Edit::Text(at, text) => {
            let at = place(*at);
            ids.splice(at..at, encode(model, text));
        }
        Edit::Drop(at) => {
            let at = place(*at);
            if at + 1 < ids.len() {
                ids.remove(at);
            }
        }
        Edit::Cut(at) => {
            let at = place(*at);
            ids.truncate(at.max(1));
            return ControlFlow::Break(());
        }
    }
    ControlFlow::Continue(())
}

/// What came of an answer sent back with its `replay`.
#[derive(Default)]
struct Held {
    continued: bool,
    with_lengths: bool,
    /// The next prompt's text begins with the answer's, so its ids had to.
    kept: bool,
}

/// **A `replay` that is given reproduces the sampled ids**: whatever was sampled, the
/// items sent back with it, in the next turn of their conversation, are a prompt that
/// begins with the one before and then those ids, wherever they are its text at all. One
/// cut off where it can be continued is the whole of the prompt that continues it.
#[test]
fn a_given_replay_is_the_sampled_ids() {
    for dev in MODELS {
        let model = dev.loaded();
        let asked = asked();
        let canonical = canonical(
            &model,
            &asked,
            "The café wants a forecast, naïvely put.",
            "Let me look — über quickly.",
        );
        let mut runner = TestRunner::new(Config {
            cases: 600,
            failure_persistence: None,
            ..Config::default()
        });
        let check = |edits: &[Edit]| -> Result<Held, TestCaseError> {
            let mut sampled = canonical.clone();
            let _ = edits
                .iter()
                .try_for_each(|edit| apply(&model, &mut sampled, edit));
            let Some(answer) = read(&model, &asked, &sampled) else {
                return Ok(Held::default());
            };
            let Checkable {
                prompt,
                items,
                checked,
                sent_back,
            } = answer;
            let replay = checked.replay(&model, items.clone(), sent_back, &|| false);
            let Some(replay) = replay else {
                prop_assert_eq!(sent_back, SentBack::Ended, "one that continues replays");
                return Ok(Held::default());
            };
            let continued = sent_back == SentBack::ToContinue;
            let with_lengths = replay.tokens.iter().any(Option::is_some);
            let held = [prompt, sampled].concat();
            let text = |ids: &[u32]| -> Vec<u8> {
                ids.iter()
                    .flat_map(|id| bytes_of(&model, *id).unwrap().0)
                    .collect()
            };
            // What was left unfinished and does not go on is sent in no request.
            let mut items = items;
            if !continued {
                items.retain(|item| !matches!(item, Item::Unfinished { .. }));
            }
            let following = if continued { continuing } else { next };
            let (canonically, _) = prepare(&model, &following(&asked, &items, None)).unwrap();
            let (sent_back, _) =
                prepare(&model, &following(&asked, &items, Some(&replay))).unwrap();
            let (canonically, sent_back) = (canonically.request.prompt, sent_back.request.prompt);
            // The lengths change no text.
            prop_assert_eq!(text(&canonically), text(&sent_back));
            if continued {
                prop_assert_eq!(&sent_back, &held);
            }
            let kept = text(&canonically).starts_with(&text(&held));
            if kept {
                prop_assert!(sent_back.starts_with(&held));
            }
            Ok(Held {
                continued,
                with_lengths,
                kept,
            })
        };
        // The answer as it is, then each of its tokens in turn as its bytes.
        assert!(check(&[]).unwrap().kept, "{}", dev.id);
        let (mut with_lengths, mut kept) = (0, 0);
        for at in 0..canonical.len() {
            let at = (at << 16).div_ceil(canonical.len() - 1).min(0xffff);
            let held = check(&[Edit::Bytes(at as u16)]).unwrap();
            with_lengths += usize::from(held.with_lengths && held.kept);
            kept += usize::from(held.kept);
        }
        // Cut after each of its tokens.
        let cuts = (0..canonical.len())
            .map(|at| (at << 16).div_ceil(canonical.len() - 1).min(0xffff) as u16)
            .filter(|at| {
                check(&[Edit::Bytes(*at / 2), Edit::Cut(*at)])
                    .unwrap()
                    .continued
            })
            .count();
        assert!(cuts > 10, "{}: {cuts} cuts continue", dev.id);
        eprintln!(
            "{}: {cuts} cuts continue, {with_lengths} with lengths, {kept} kept, of {}",
            dev.id,
            canonical.len()
        );
        assert!(with_lengths > 10, "{}: {with_lengths}", dev.id);
        runner
            .run(&prop::collection::vec(edit(), 0..6), |edits| {
                check(&edits).map(|_| ())
            })
            .unwrap();
    }
}

/// **So does the `replay` of an answer that went on from an unfinished item**, of the
/// whole turn: cut after every token in and around its calls, and gone on with to its end
/// or cut again, its items sent back with what both answers said of their lengths are the
/// ids sampled.
#[test]
fn a_replay_covers_an_answer_that_went_on_from_a_call() {
    for dev in MODELS {
        let model = dev.loaded();
        if !model.codec().format().continues_unfinished() {
            continue;
        }
        let asked = asked();
        let canonical = canonical(&model, &asked, "So.", "Let me look.");
        let prompt = prepare(&model, &asked).unwrap().0.request.prompt;
        let text_of = |ids: &[u32]| -> Vec<u8> {
            let bytes = ids.iter().flat_map(|id| bytes_of(&model, *id).unwrap().0);
            bytes.collect()
        };
        let (mut ended, mut cut_again, mut with_lengths) = (0, 0, 0);
        // Canonical, and with every other token of its text as its bytes: of Muse's, not of
        // a header, which no item has the lengths of.
        for split in [false, true] {
            let mut sampled = Vec::new();
            let mut header = model.codec().format() == PromptFormat::MuseGlimmer15;
            for (at, id) in canonical.iter().enumerate() {
                match bytes_of(&model, *id).unwrap() {
                    (bytes, false) if split && !header && at % 2 == 0 => {
                        sampled.extend(bytes.iter().map(|b| ordinary(&model, &[*b]).unwrap()));
                    }
                    (bytes, added) => {
                        sampled.push(*id);
                        header = (header || (added && bytes == b"<|start|>"))
                            && !(added && bytes == b"<|message|>");
                    }
                }
            }
            for cut in 1..sampled.len() {
                let first = read(&model, &asked, &sampled[..cut]).unwrap();
                if !matches!(first.items.last(), Some(Item::Unfinished { .. }))
                    || first.sent_back != SentBack::ToContinue
                {
                    continue;
                }
                // DeepSeek's finished calls take no lengths.
                let call = |item: &Item| matches!(item, Item::FunctionCall { .. });
                let deepseek = model.codec().format() == PromptFormat::DeepSeekV41;
                let untold = |items: &[Item]| deepseek && split && items.iter().any(call);
                let replay =
                    (first.checked).replay(&model, first.items.clone(), first.sent_back, &|| false);
                assert_eq!(replay.is_none(), untold(&first.items), "{} {cut}", dev.id);
                let Some(replay) = replay else {
                    continue;
                };
                with_lengths += usize::from(replay.tokens.last().unwrap().is_some());
                let next = continuing(&asked, &first.items, Some(&replay));
                let held = [&prompt[..], &sampled[..cut]].concat();
                assert_eq!(prepare(&model, &next).unwrap().0.request.prompt, held);
                // And is priced for no fewer, beside what the format says of the tools.
                let sent: Request = serde_json::from_value(next.clone()).unwrap();
                let priced = prompt_tokens(&sent.input, sent.tools.as_deref());
                let own = match model.codec().format() {
                    PromptFormat::MuseGlimmer15 => 528,
                    _ => 400,
                };
                assert!(priced + own >= held.len() as u64, "{} cut at {cut}", dev.id);

                // Each of the turn's items before the unfinished one, as it was sent.
                let before = &next["input"].as_array().unwrap()[1..first.items.len()];
                for to in [(cut + 1 + sampled.len()) / 2, sampled.len()] {
                    let second = read(&model, &next, &sampled[cut..to]).unwrap();
                    let replay = second.checked.replay(
                        &model,
                        second.items.clone(),
                        second.sent_back,
                        &|| false,
                    );
                    let continued = second.sent_back == SentBack::ToContinue;
                    let Some(replay) = replay else {
                        let called = untold(&second.items);
                        assert!(!continued || called, "{}: cut at {cut}, then {to}", dev.id);
                        continue;
                    };
                    let mut turn = asked.clone();
                    (turn["input"].as_array_mut().unwrap()).extend(before.iter().cloned());
                    let whole = if continued {
                        cut_again += 1;
                        continuing(&turn, &second.items, Some(&replay))
                    } else {
                        ended += 1;
                        self::next(&turn, &second.items, Some(&replay))
                    };
                    let whole = prepare(&model, &whole).unwrap().0.request.prompt;
                    let held = [&prompt[..], &sampled[..to]].concat();
                    assert!(text_of(&whole).starts_with(&text_of(&held)));
                    assert!(whole.starts_with(&held), "{}: {cut}, then {to}", dev.id);
                }
            }
        }
        eprintln!(
            "{}: {ended} ended, {cut_again} cut again, {with_lengths} lengths",
            dev.id
        );
        assert!(
            ended > 20 && cut_again > 20 && with_lengths > 20,
            "{}",
            dev.id
        );
    }
}

/// An answer has no `replay` where a later request needs lengths of an item this one was
/// sent without: nothing tells the client of them. Here the blank line before a block of
/// calls was sampled in other tokens, which the raw text's lengths said; once the block is
/// calls, they are those of the empty message before it.
#[test]
fn no_replay_where_an_item_sent_before_lacks_its_lengths() {
    let model = DEEPSEEK.loaded();
    let asked = asked();
    let canonical = canonical(&model, &asked, "So.", "");
    let bytes = |id: &u32| bytes_of(&model, *id).unwrap();
    let added = |ids: &[u32]| ids.iter().position(|id| bytes(id).1).unwrap();
    // The blank line is between the end of the reasoning and the block's first tag.
    let line = added(&canonical) + 1;
    let tag = line + added(&canonical[line..]);
    let split: Vec<u32> = (canonical[line..tag].iter())
        .flat_map(|id| bytes(id).0)
        .map(|byte| ordinary(&model, &[byte]).unwrap())
        .collect();
    assert!(split.len() > tag - line);
    let begun = [&canonical[..line], &split, &canonical[tag..tag + 4]].concat();
    let first = read(&model, &asked, &begun).unwrap();
    let replay = (first.checked)
        .replay(&model, first.items.clone(), first.sent_back, &|| false)
        .unwrap();
    let mut next = continuing(&asked, &first.items, Some(&replay));
    let input = next["input"].as_array_mut().unwrap();
    let empty = json!({"type": "message", "role": "assistant", "content": ""});
    input.insert(input.len() - 1, empty);
    let second = read(&model, &next, &canonical[tag + 4..]).unwrap();
    assert!(matches!(second.items[..], [Item::FunctionCall { .. }, ..]));
    let replay = second
        .checked
        .replay(&model, second.items, second.sent_back, &|| false);
    assert_eq!(replay, None);
}

/// What the check costs by the answer's length, its text in the tokenizer's own tokens
/// and, the longest `replay` it can have, in single bytes. Meant for the build a node is
/// deployed in: `cargo test --release --test replay -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement"]
fn the_cost_of_a_check() {
    const PROSE: &str = "The harbour's old café, naïvely rebuilt in 1987, serves 東京 tea; \
        its keeper (a retired pilot) writes `fn main() {}` on every receipt.\n";
    for dev in MODELS {
        let model = dev.loaded();
        let asked = asked();
        let whole = encode(&model, PROSE).len();
        for tokens in [1_024usize, 8_192, 65_536] {
            for split in [false, true] {
                let each = if split { PROSE.len() } else { whole };
                let half = PROSE.repeat(tokens.div_ceil(2 * each));
                let mut sampled = canonical(&model, &asked, half.trim(), half.trim());
                if split {
                    // A call is not split: some formats take no lengths for one.
                    let text = half.trim().len() * 2;
                    let mut read = 0;
                    sampled = sampled
                        .iter()
                        .flat_map(|id| match bytes_of(&model, *id).unwrap() {
                            (bytes, false) if read < text => {
                                read += bytes.len();
                                bytes
                                    .iter()
                                    .map(|b| ordinary(&model, &[*b]).unwrap())
                                    .collect()
                            }
                            _ => vec![*id],
                        })
                        .collect();
                }
                let runs: Vec<(Duration, Replay)> = (0..3)
                    .map(|_| {
                        let answer = read(&model, &asked, &sampled).unwrap();
                        let start = Instant::now();
                        let replay =
                            answer
                                .checked
                                .replay(&model, answer.items, answer.sent_back, &|| false);
                        (start.elapsed(), replay.expect("the answer replays"))
                    })
                    .collect();
                let (took, replay) = runs.iter().min_by_key(|(took, _)| *took).unwrap();
                println!(
                    "{:13} {:6} tokens, {}: {took:>9.2?}, a replay of {} bytes",
                    dev.id,
                    sampled.len(),
                    if split { "in bytes " } else { "canonical" },
                    serde_json::to_string(replay).unwrap().len()
                );
            }
        }
    }
}
