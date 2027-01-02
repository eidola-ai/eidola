//! **Whatever an answer gave out before `response.not_continuable` can be resumed from**,
//! in every format and at every event, with no `response.done` to say so: sent back, it is
//! the prompt and the tokens the model had sampled by then, and the answer that goes on is
//! the one that was not cut. And an answer a length ended without that event is
//! `continuable`, where there is room. In a format that takes an unfinished item back, all
//! of it goes back: a call half written as that item, and a finished one as the call it is.
//!
//! Held over written cases and over random output made to break it: tags as tokens and
//! spelled, whole and in pieces; calls, and blocks that are none; control tokens where none
//! belong; bytes that are no text; characters that compose; and stop sequences. The
//! events are the node's own, read from tokens in process.

mod common;

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use common::{DEEPSEEK, DevModel, MIMO, MUSE, QWEN, QWEN4, QWEN35};
use eidola_common::items::events::{Event, StartedItem};
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::FinishReason as Finish;
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::muse::EOT;
use eidola_engine_chat::replay::Codec as _;
use eidola_server_engine::items::{self, Answer};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::pipeline::{self, Decoder};
use serde_json::{Value, json};

const WINDOW: u32 = 1 << 20;

// ---------------------------------------------------------------------------------------
// What a node says of an answer, and what its client makes of it.
// ---------------------------------------------------------------------------------------

/// An answer a model gave: its events, and how it ended.
struct Said {
    events: Vec<Event>,
    /// On an ending at a length.
    continuable: Option<bool>,
    /// The ending gave out text it had held.
    flushed: bool,
}

impl Said {
    /// Where the event is, which comes once at most.
    fn warning(&self) -> Option<usize> {
        let warns = |event: &Event| *event == Event::NotContinuable;
        let count = self.events.iter().filter(|event| warns(event)).count();
        assert!(count <= 1, "{:?}", self.events);
        self.events.iter().position(warns)
    }

    /// How many of the events can be resumed from.
    fn resumable(&self) -> usize {
        self.warning().unwrap_or(self.events.len())
    }
}

/// The events of the answer `ids` are to `asked`, ended by `finish`, which are the same
/// whether the engine says all of it at once or a token at a time and then the ending.
fn say(model: &Arc<LoadedModel>, asked: &Value, ids: &[u32], finish: Finish) -> Said {
    let at_once = read(model, asked, &[(ids, Some(finish))]);
    let (before, last) = match finish {
        Finish::Stop => ids.split_at(ids.len() - 1),
        _ => (ids, &[][..]),
    };
    let mut reads: Vec<_> = before.chunks(1).map(|id| (id, None)).collect();
    reads.push((last, Some(finish)));
    let apart = read(model, asked, &reads);
    assert_eq!(at_once.events, apart.events, "{ids:?} to {asked}");
    assert_eq!(at_once.continuable, apart.continuable);
    apart
}

/// The events of the answer to `asked` that the engine says in `reads`.
fn read(model: &Arc<LoadedModel>, asked: &Value, reads: &[(&[u32], Option<Finish>)]) -> Said {
    let body = asked.to_string();
    let (request, mut answer_of) =
        items::parse_request(body.as_bytes(), asked["model"].as_str().unwrap()).unwrap();
    let prepared = pipeline::prepare(model, &SaltDeriver::new(), WINDOW, 1, request).unwrap();
    let mut decoder = Decoder::new(model.clone(), prepared.output, prepared.stop, "c".into())
        .resuming(prepared.resumed);
    let mut events = Vec::new();
    if decoder.starts_severed() {
        events.push(Event::NotContinuable);
    }
    let mut answer = match answer_of.continued.take() {
        Some(item) => Answer::continuing(item, &mut events),
        None => Answer::default(),
    };
    answer.open(&mut decoder, &mut events);
    let (mut continuable, mut flushed) = (None, false);
    for (ids, finish) in reads {
        let given = events.len();
        let step = (answer.read(&mut decoder, ids, *finish, &mut events)).unwrap();
        if step.finish.is_some() {
            continuable = step.continuable;
            flushed = finish.is_some()
                && (events[given..].iter()).any(|e| !matches!(e, Event::NotContinuable));
            break;
        }
    }
    answer.finish(&mut events);
    Said {
        events,
        continuable,
        flushed,
    }
}

fn takes_unfinished(dev: &str) -> bool {
    let dev = [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4, &MUSE]
        .into_iter()
        .find(|known| known.id == dev)
        .unwrap();
    dev.loaded().codec().format().continues_unfinished()
}

/// The items a client has of the answer to `asked` after `events`, each as it is sent
/// back, those the request sent of it first. One that has only started is not kept, nor a
/// call that has not ended.
fn kept(asked: &Value, events: &[Event]) -> Vec<Value> {
    let (mut items, replaced) = given(asked, events);
    items.extend(replaced);
    items
}

/// [`kept`], and apart from them the unfinished item the request sent, while nothing of the
/// one that replaces it has come. An answer that has ended has replaced it.
fn given(asked: &Value, events: &[Event]) -> (Vec<Value>, Option<Value>) {
    // All but the user's message, the last going on with the answer's first, or replaced by
    // it where it is unfinished.
    let mut items = asked["input"].as_array().unwrap()[1..].to_vec();
    let replaced = items.pop_if(|item| item["type"] == "unfinished");
    let resumes = usize::from(replaced.is_none() && !items.is_empty());
    let base = items.len() - resumes;
    let mut open = false;
    for event in events {
        match event {
            Event::ItemStarted { .. } => open = true,
            Event::ItemDone { .. } => open = false,
            _ => {}
        }
        match event {
            Event::ItemStarted { index, item } => {
                if (*index as usize) < resumes {
                    continue;
                }
                items.push(match item {
                    StartedItem::Message { phase } => {
                        let mut item = json!({"type": "message", "role": "assistant", "content": ""});
                        if let Some(phase) = phase {
                            item["phase"] = json!(phase);
                        }
                        item
                    }
                    StartedItem::Reasoning => json!({"type": "reasoning", "content": ""}),
                    StartedItem::FunctionCall { call_id, name, .. } => {
                        json!({"type": "function_call", "call_id": call_id, "name": name, "arguments": ""})
                    }
                    StartedItem::Unfinished => json!({"type": "unfinished", "content": ""}),
                });
            }
            Event::ItemDelta { index, delta, .. } => {
                assert_eq!(base + *index as usize + 1, items.len());
                let item = items.last_mut().unwrap();
                let name = match item["type"].as_str() {
                    Some("function_call") => "arguments",
                    _ => "content",
                };
                item[name] = (item[name].as_str().unwrap().to_string() + delta).into();
            }
            Event::ItemDone { index, phase } => {
                assert_eq!(base + *index as usize + 1, items.len());
                let item = &mut items[base + *index as usize];
                let Some(phase) = phase else { continue };
                // Of a continued item, what it was when it was cut is the request's.
                let continued = resumes > 0 && *index == 0;
                let said = item["phase"].take();
                assert!(
                    continued || said.is_null() || said == json!(phase),
                    "{events:?}"
                );
                item["phase"] = json!(phase);
            }
            _ => {}
        }
    }
    for item in &mut items {
        item.as_object_mut().unwrap().remove("status");
    }
    let whole = |item: &Value| item["type"] == "function_call" || item["type"] == "unfinished";
    items.pop_if(|item| open && whole(item));
    items.pop_if(|item| item["content"] == "" && item["type"] != "unfinished");
    let replaced = replaced.filter(|_| items.len() == base);
    (items, replaced)
}

/// The request that goes on with `items`, an answer to `asked` so far.
fn resuming(asked: &Value, mut items: Vec<Value>) -> Value {
    let Some(last) = items.last_mut() else {
        return asked.clone();
    };
    match last["type"].as_str().unwrap() {
        "unfinished" => {}
        "function_call" if takes_unfinished(asked["model"].as_str().unwrap()) => {
            items.push(json!({"type": "unfinished", "content": ""}));
        }
        _ => last["status"] = "incomplete".into(),
    }
    let mut next = asked.clone();
    let input = next["input"].as_array_mut().unwrap();
    input.truncate(1);
    input.extend(items);
    next
}

/// What an answer's items say, but for the ids of its calls. Neighbouring messages are
/// one: what an unfinished item became is an item of its own, though it be text.
fn told(items: Vec<Value>) -> Vec<(String, String, String)> {
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    let mut told: Vec<(String, String, String)> = Vec::new();
    for item in &items {
        let said = text(&item["content"]) + &text(&item["arguments"]);
        match told.last_mut() {
            Some((kind, _, before)) if kind == "message" && item["type"] == "message" => {
                before.push_str(&said);
            }
            _ => told.push((text(&item["type"]), text(&item["name"]), said)),
        }
    }
    told
}

// ---------------------------------------------------------------------------------------
// Tokens.
// ---------------------------------------------------------------------------------------

fn prompt(model: &LoadedModel, asked: &Value) -> Result<Vec<u32>, String> {
    let body = asked.to_string();
    let (request, _) = items::parse_request(body.as_bytes(), asked["model"].as_str().unwrap())
        .map_err(|e| e.to_string())?;
    pipeline::prepare(model, &SaltDeriver::new(), WINDOW, 1, request)
        .map(|prepared| prepared.request.prompt)
        .map_err(|e| e.to_string())
}

fn token(model: &LoadedModel, id: u32) -> (&[u8], bool) {
    match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.token(id),
        Codec::Qwen4(tokenizer) => tokenizer.token(id),
    }
    .unwrap()
}

/// What a model reads `ids` as: each byte of their text, and each added token as itself.
fn read_as(model: &LoadedModel, ids: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for id in ids {
        match token(model, *id) {
            (_, true) => out.push(256 + id),
            (bytes, false) => out.extend(bytes.iter().map(|b| u32::from(*b))),
        }
    }
    out
}

/// `text` as its format encodes it, its tags as their tokens.
fn tagged(model: &LoadedModel, text: &str) -> Vec<u32> {
    match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.encode(text).unwrap(),
        Codec::Qwen4(tokenizer) => tokenizer.encode_with_specials(text).unwrap(),
    }
}

/// `bytes`, a token to each.
fn spelled(model: &LoadedModel, bytes: &[u8]) -> Vec<u32> {
    let id = |b: &u8| match model.codec() {
        Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => {
            tokenizer.ordinary_token(&[*b]).unwrap()
        }
        Codec::Qwen4(tokenizer) => tokenizer.ordinary_token(&[*b]).unwrap(),
    };
    bytes.iter().map(id).collect()
}

/// What the model ends its turn with.
fn eos(model: &LoadedModel) -> u32 {
    match model.codec() {
        Codec::Muse(tokenizer) => tokenizer.token_to_id(EOT).unwrap(),
        codec => codec.eos_token_ids()[0],
    }
}

fn request(dev: &DevModel, effort: Option<&str>, stop: Option<&str>) -> Value {
    let mut asked = json!({
        "model": dev.id,
        "input": [{"type": "message", "role": "user", "content": "What of the weather?"}],
        "tools": [{
            "type": "function",
            "name": "weather",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "number"},
                "units": {"type": "object"},
                "brief": {"type": "boolean"},
            }},
        }],
    });
    if let Some(effort) = effort {
        asked["reasoning_effort"] = effort.into();
    }
    if let Some(stop) = stop {
        asked["stop"] = json!([stop]);
    }
    asked
}

// ---------------------------------------------------------------------------------------
// The rule.
// ---------------------------------------------------------------------------------------

/// What was seen, so that a test can say it saw enough.
#[derive(Debug, Default)]
struct Seen {
    /// Places an answer was resumed from, and how many of them were the sampled ids
    /// themselves rather than only their text and control tokens.
    resumed: usize,
    same_ids: usize,
    /// Of those places, the ones inside a token's text.
    inside: usize,
    /// Answers that said they could no longer be continued: partway, and at their end.
    warned: usize,
    warned_at_end: usize,
    /// Length endings that can be continued.
    continuable: usize,
}

/// Holds the answer `ids` are to `asked` to the rule, and what it goes on to be from up
/// to `deep` of the places it can be resumed from.
fn hold(model: &Arc<LoadedModel>, asked: &Value, ids: &[u32], deep: usize, seen: &mut Seen) {
    let first = asked["input"].as_array().unwrap().len() == 1;
    let case = || {
        let text: Vec<u8> = ids
            .iter()
            .flat_map(|id| token(model, *id).0.to_vec())
            .collect();
        let text = String::from_utf8_lossy(&text).into_owned();
        format!("{} {text:?} {ids:?} to {asked}", asked["model"])
    };
    let ends = ids.last() == Some(&eos(model));
    let finish = if ends { Finish::Stop } else { Finish::Length };
    let whole = say(model, asked, ids, finish);
    let start = prompt(model, asked).unwrap();
    let begins = read_as(model, &start);
    let said = &ids[..ids.len() - usize::from(ends)];
    let sampled = [&begins[..], &read_as(model, said)].concat();

    // At every event, as a client that lost the stream there has it.
    let mut places: BTreeSet<usize> = BTreeSet::new();
    for at in 0..=whole.resumable() {
        let events = &whole.events[..at];
        let next = resuming(asked, kept(asked, events));
        let sent = prompt(model, &next)
            .unwrap_or_else(|e| panic!("refused at event {at}, {e}: {}", case()));
        let read = read_as(model, &sent);
        assert!(
            read.len() >= begins.len() && sampled.starts_with(&read),
            "not what was sampled at event {at} of {:?}: {}",
            whole.events,
            case()
        );
        let new = read.len() - begins.len();
        // Nor is it another if an item that has only started is sent back empty.
        let items = kept(asked, events);
        if let Some(Event::ItemStarted { item, .. }) = events.last()
            && items.last().is_none_or(|last| last["type"] == "reasoning")
            && let StartedItem::Message { phase } = item
        {
            let mut empty = json!({"type": "message", "role": "assistant", "content": ""});
            if let Some(phase) = phase {
                empty["phase"] = json!(phase);
            }
            let next = resuming(asked, [items, vec![empty]].concat());
            let read = read_as(model, &prompt(model, &next).unwrap());
            assert!(read.len() >= begins.len() + new && sampled.starts_with(&read));
        }
        if !places.insert(new) {
            continue;
        }
        seen.resumed += 1;
        // The tokens it is the text of, where it does not end inside one.
        let mut length = 0;
        let mut ends_at = (0..=said.len()).map(|n| {
            length += match n {
                0 => 0,
                n => read_as(model, &said[n - 1..n]).len(),
            };
            (n, length)
        });
        let Some((tokens, _)) = ends_at.find(|(_, length)| *length == new) else {
            seen.inside += 1;
            continue;
        };
        seen.same_ids += usize::from(sent == [&start[..], &said[..tokens]].concat());
        if tokens == 0 {
            continue;
        }
        // The model goes on as it did.
        let rest = &ids[tokens..];
        if rest.is_empty() {
            continue;
        }
        let again = say(model, &next, rest, finish);
        assert_eq!(
            told(given(&next, &again.events).0),
            told(given(asked, &whole.events).0),
            "resumed at event {at}, token {tokens}: {}",
            case()
        );
        if deep > 0 && places.len() % 3 == 2 {
            hold(model, &next, rest, deep - 1, seen);
        }
    }

    // Cut after every token; of an answer that goes on, after its first ones.
    for cut in (1..=said.len()).take(if first { usize::MAX } else { 8 }) {
        let cut_off = say(model, asked, &ids[..cut], Finish::Length);
        let Some(continuable) = cut_off.continuable else {
            break; // A stop sequence ended it before.
        };
        let warning = cut_off.warning();
        assert_eq!(
            continuable,
            warning.is_none(),
            "cut at {cut}, {:?}: {}",
            cut_off.events,
            case()
        );
        let events = &cut_off.events[..cut_off.resumable()];
        let next = resuming(asked, kept(asked, events));
        let sent = prompt(model, &next)
            .unwrap_or_else(|e| panic!("refused when cut at {cut}, {e}: {}", case()));
        let had = [&begins[..], &read_as(model, &ids[..cut])].concat();
        let read = read_as(model, &sent);
        assert!(had.starts_with(&read), "cut at {cut}: {}", case());
        if continuable {
            assert_eq!(read, had, "cut at {cut}: {}", case());
            seen.continuable += 1;
            // And it goes on as it would have: nothing was half read.
            if cut < ids.len() {
                let again = say(model, &next, &ids[cut..], finish);
                assert_eq!(
                    told(given(&next, &again.events).0),
                    told(given(asked, &whole.events).0),
                    "gone on with when cut at {cut}: {}",
                    case()
                );
            }
        }
    }

    let Some(warning) = whole.warning() else {
        return;
    };
    if whole.flushed {
        seen.warned_at_end += 1;
    } else {
        seen.warned += 1;
    }
    // Nor does it say so of an answer that could be: what it went on to give out is not
    // what was sampled, or was held when it ended, or is in a block where a format takes
    // none back, or reads as one that was given out as text.
    if asked.get("stop").is_some() || whole.flushed {
        return;
    }
    let items = kept(asked, &whole.events);
    let open = match model.codec().format() {
        PromptFormat::DeepSeekV41 => "<｜DSML｜ calls>",
        // A call's own end says whether it comes back.
        PromptFormat::MuseGlimmer15 => "<atem:function_calls>",
        _ => "<tool_call>",
    };
    let text = |item: &Value| item["type"] != "function_call" && item.to_string().contains(open);
    let block = |item: &Value| item["type"] == "function_call" || text(item);
    // Qwen4 reads a block by its tokens, so its text is no block.
    let by_text = model.codec().format() != PromptFormat::Qwen4;
    let lost = (items.iter().any(block) && !takes_unfinished(asked["model"].as_str().unwrap()))
        || (items.iter().any(text) && by_text)
        || prompt(model, &resuming(asked, items)).map(|ids| read_as(model, &ids))
            != Ok(sampled.clone());
    assert!(lost, "a needless event {warning}: {}", case());
}

// ---------------------------------------------------------------------------------------
// Answers.
// ---------------------------------------------------------------------------------------

/// A call as the model's format writes it.
fn call(format: PromptFormat, name: &str, city: &str) -> String {
    match format {
        PromptFormat::MimoV26 => format!(
            "<tool_call><function={name}><parameter=city>{city}</parameter></function></tool_call>"
        ),
        PromptFormat::DeepSeekV41 => format!(
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"{name}\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">{city}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ),
        PromptFormat::MuseGlimmer15 => format!(
            "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"city\">{city}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        ),
        _ => format!(
            "<tool_call>\n<function={name}>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>"
        ),
    }
}

/// Values of a call's parameters that are no strings: written as a prompt writes them, and
/// not.
const VALUES: [(&str, &str, bool); 9] = [
    ("days", "3", true),
    ("days", "1.5", true),
    ("units", "{\"t\": \"°C\", \"v\": [1, null]}", true),
    ("days", "1.50", false),
    ("days", "1e3", false),
    ("units", "{\"t\":\"C\"}", false),
    ("units", "{\n  \"t\": \"C\"\n}", false),
    ("units", "{\"t\": \"\\u00b0C\"}", false),
    ("brief", "True", false),
];

/// A call of `weather` with one parameter that is no string.
fn valued(format: PromptFormat, key: &str, value: &str) -> String {
    let (name, ours) = match format {
        PromptFormat::DeepSeekV41 => (
            "name=\"city\" string=\"true\"",
            "name=\"KEY\" string=\"false\"",
        ),
        PromptFormat::MuseGlimmer15 => ("name=\"city\"", "name=\"KEY\""),
        _ => ("parameter=city", "parameter=KEY"),
    };
    call(format, "weather", value).replace(name, &ours.replace("KEY", key))
}

/// What a new answer that thinks opens with.
fn opening(format: PromptFormat) -> &'static str {
    match format {
        PromptFormat::MimoV26 => "<think>",
        _ => "",
    }
}

/// Answers written for each cause the event has, and for what only looks like one.
fn written(dev: &DevModel) {
    let model = dev.loaded();
    let format = model.codec().format();
    if format == PromptFormat::MuseGlimmer15 {
        return written_by_muse(dev);
    }
    let open = opening(format);
    let end = eos(&model);
    let text = |text: &str| tagged(&model, text);
    let bytes = |text: &[u8]| spelled(&model, text);
    let sunny = call(format, "weather", "Zürich");
    let unknown = call(format, "tide", "Zürich");
    let image = "<｜deepseek_image｜>".as_bytes();
    let prose = "\n\nLet me look — über\n ";
    let thought = [
        text(&format!("{open}\n The café…  </think>{prose}{sunny}")),
        text(&format!("{open}So.</think>A.\n\n{sunny}\n{sunny}\n then")),
        text(&format!("{open}So.</think>{unknown} then {sunny}")),
        // No closing tag, a spelled one, and one with nothing before or after it.
        text(&format!("{open}So{sunny}")),
        [text(&format!("{open}So.")), bytes(b"</think>Yes, so.")].concat(),
        text(&format!("{open}</think>Straight to it.")),
        text(&format!("{open}So.</think>")),
        // The opening tag again, missing, and spelled.
        text(&format!("{open}<think>So.</think>Yes.")),
        text("So.</think>Yes."),
        [bytes(b"<think><thi"), text("So.</think>Yes.")].concat(),
        // Half a tag when it ends, and one that came to nothing.
        text(&format!("{open}So</thi")),
        text(&format!("{open}So</thinner.</think>A <tool_box.")),
    ];
    let plain = [
        text(&format!("{prose}{sunny}")),
        text(&format!("{sunny}{unknown}")),
        [text("A "), bytes(unknown.as_bytes()), text(" B")].concat(),
        [text("A "), bytes(sunny.as_bytes()), text(" B")].concat(),
        text("A <think>b</think> c"),
        [text("A "), bytes(b"<think>b</think> c")].concat(),
        text("A <tool_call>\n<func"),
        text("A \n\n<｜DSML｜ calls>\n</｜DSML｜ calls> B"),
        text("A \n\n"),
        // A stop sequence, whole.
        text("A B, über\n quick. C"),
        // Not text: a stray byte, and a character that never ends.
        [text("A "), bytes(&[0xff]), text(" B")].concat(),
        [text("A "), bytes(&[0xe2, 0x82])].concat(),
        [text("A "), bytes("€".as_bytes()), text(" B")].concat(),
        // A control token the text leaves out, or shows.
        text("A <|im_start|>B"),
        text("A <｜User｜>B"),
        // Characters that compose, and the image DeepSeek refuses.
        text("A cafe\u{301} B"),
        [text("A cafe"), bytes("\u{301}".as_bytes())].concat(),
        text("A q\u{323}\u{301} B"),
        [text("A "), bytes(image), text(" B")].concat(),
        [text("A "), bytes(&image[..9]), text(" B")].concat(),
    ];
    let valued: Vec<Vec<u32>> = (VALUES.iter())
        .map(|(key, value, _)| text(&format!("A.\n{}", valued(format, key, value))))
        .collect();
    let mut seen = Seen::default();
    for (effort, answers) in [
        ("high", &thought[..]),
        ("none", &plain[..]),
        ("none", &valued),
    ] {
        for stop in [None, Some("über\n quick"), Some("B")] {
            let asked = request(dev, Some(effort), stop);
            for ids in answers {
                let deep = if stop.is_none() { 2 } else { 1 };
                hold(
                    &model,
                    &asked,
                    &[&ids[..], &[end]].concat(),
                    deep,
                    &mut seen,
                );
                hold(&model, &asked, ids, 0, &mut seen);
            }
        }
    }
    // A stop sequence that begins inside a control token's name.
    let asked = request(dev, Some("none"), Some("start|>"));
    hold(&model, &asked, &text("A <|im_start|>B"), 0, &mut seen);
    eprintln!("{}: {seen:?}", dev.id);
    assert!(seen.warned > 20 && seen.warned_at_end > 5, "{seen:?}");
    assert!(seen.continuable > 200, "{seen:?}");
}

/// [`written`], of messages to recipients: every event of an answer is a place its stream
/// may be lost at, inside commentary, inside the answer and where either has only started.
fn written_by_muse(dev: &DevModel) {
    let model = dev.loaded();
    let format = model.codec().format();
    let end = eos(&model);
    let text = |text: &str| tagged(&model, text);
    let bytes = |text: &[u8]| spelled(&model, text);
    let sunny = call(format, "weather", "Zürich");
    let unknown = call(format, "tide", "Zürich");
    let to = |to: &str, said: &str| format!("<|start|>assistant to={to}<|message|>{said}");
    let (begun, ended) = sunny.split_once("rich").unwrap();
    let think = " to=self<|message|>\n The café…  <|eom|>";
    let look = to("commentary", "\n\nLet me look — über\n <|eom|>");
    let answer = to("user", "It is sunny, über\n quick. B");
    let weather = to("weather", &format!("{sunny}<|eom|>"));
    let answers = [
        text(&format!("{think}{look}{weather}{answer}")),
        text(&format!(
            "{think}{weather}{weather}<|start|>assistant{think}{answer}"
        )),
        text(&format!("{think}{weather}{think}{answer}")),
        text(&format!("{think}{look}{look}{}", to("weather", &sunny))),
        text(" to=user<|message|>Hi"),
        text(" to=commentary<|message|>Hm, B<|eom|>"),
        // Messages that say nothing.
        text(&format!(" to=self<|message|><|eom|>{answer}")),
        text(&format!("{think} to=user<|message|>")),
        // To nobody, to no tool, and a call that is none.
        text(&format!("{think}{}", to("tide", &unknown))),
        text("<|message|>Hi"),
        text(&format!("{look}{}", to("weather", "sunny?"))),
        text(&format!("{look}{}", to("weather", &format!("A {sunny} B")))),
        // Arguments a prompt writes otherwise.
        text(&format!(
            "{think}{look}{}",
            to("weather", &sunny.replace("\n", ""))
        )),
        // A header in the middle of a text, as the model is known to write, and spelled.
        text(&format!("{think}{look} to=weather<|message|>{sunny}")),
        [
            text(" to=self<|message|>So"),
            bytes(b"<|eom|><|start|>assistant to=user<|message|>"),
            text("<|eom|>"),
        ]
        .concat(),
        // A header in other ids than a prompt's.
        [bytes(b" to=user"), text("<|message|>Hi")].concat(),
        // Control tokens where none belong.
        text(" to=user<|message|>A <|patch|> B"),
        text(" to=user<|message|>A<|start|>user<|message|>B"),
        // Not text: a stray byte, and a character that never ends.
        [text(" to=user<|message|>A "), bytes(&[0xff]), text(" B")].concat(),
        [text(" to=user<|message|>A "), bytes(&[0xe2, 0x82])].concat(),
        // The same in reasoning, in a call, and in the name a call is to.
        [
            text(&format!("{look}<|start|>assistant to=self<|message|>So ")),
            bytes(&[0xff]),
            text(&format!("<|eom|>{answer}")),
        ]
        .concat(),
        [
            text(&format!("{think}{}", to("weather", begun))),
            bytes(&[0xe6]),
            text(&format!("{ended}<|eom|>{answer}")),
        ]
        .concat(),
        [
            text(&format!("{look}<|start|>assistant to=weather")),
            bytes(&[0xff]),
            text(&format!("<|message|>{sunny}")),
        ]
        .concat(),
        // The released model's slips: its tool named twice, and its block opened twice.
        text(&format!(
            "{think}{}{answer}",
            to(
                "weather",
                &format!("{}<|eom|>", sunny.replace("weather", "weather.weather"))
            )
        )),
        text(&format!(
            "{think}{look}{}",
            to("weather", &format!("<atem:function_calls>\n{sunny}"))
        )),
        [
            text(" to=commentary<|message|>A "),
            bytes("€".as_bytes()),
            text(" B"),
        ]
        .concat(),
        text(" to=user<|message|>A cafe\u{301} B"),
    ];
    let mut seen = Seen::default();
    for stop in [None, Some("über\n quick"), Some("B"), Some("assistant to")] {
        let asked = request(dev, None, stop);
        for ids in &answers {
            let deep = if stop.is_none() { 2 } else { 1 };
            hold(
                &model,
                &asked,
                &[&ids[..], &[end]].concat(),
                deep,
                &mut seen,
            );
            hold(&model, &asked, ids, 0, &mut seen);
        }
    }
    eprintln!("{}: {seen:?}", dev.id);
    assert!(seen.warned > 20 && seen.warned_at_end > 5, "{seen:?}");
    assert!(seen.continuable > 200, "{seen:?}");
}

/// A generator of `u64`s: SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn of<'a, T: ?Sized>(&mut self, all: &[&'a T]) -> &'a T {
        all[self.below(all.len())]
    }
}

const WORDS: [&str; 18] = [
    "So", " the", "e", "\u{301}", "\u{323}", "é", " ", "\n", "\n\n", "  \n", "<", "</", "｜",
    "東京", "🚀", ".", "가", "\u{11a8}",
];
const MUSE_TAGS: [&str; 12] = [
    "<|eom|>",
    "<|eom|>",
    "<|start|>",
    "<|message|>",
    "<|start|>assistant",
    " to=user",
    " to=weather<|message|>",
    "<|eom|><|start|>assistant to=commentary<|message|>",
    "<|patch|>",
    "<atem:function_calls>\n",
    "</atem:invoke>\n</atem:function_calls>",
    "</atem:parameter>",
];
const TAGS: [&str; 12] = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=weather>",
    "</function>",
    "<|im_start|>",
    "<｜User｜>",
    "｜DSML｜",
    "<｜DSML｜ calls>",
    "</｜DSML｜ calls>",
    "<｜deepseek_image｜>",
];

/// Random output of `pieces` pieces, no end-of-sequence in it.
fn hostile(model: &LoadedModel, random: &mut Random, thinks: bool) -> Vec<u32> {
    let format = model.codec().format();
    let mut ids = Vec::new();
    let muse = format == PromptFormat::MuseGlimmer15;
    let tags = if muse { &MUSE_TAGS } else { &TAGS };
    // Muse's calls are messages of their own, and each of its texts is in one.
    let call = |format: PromptFormat, name: &str, city: &str| {
        let call = call(format, name, city);
        match muse {
            true => format!("<|eom|><|start|>assistant to={name}<|message|>{call}"),
            false => call,
        }
    };
    if muse && random.below(8) > 0 {
        let to = ["self", "commentary", "user", "weather"];
        ids.extend(tagged(model, &format!(" to={}<|message|>", random.of(&to))));
    }
    if thinks && random.below(8) > 0 {
        ids.extend(tagged(model, opening(format)));
    }
    let pieces = 1 + random.below(9);
    for at in 0..pieces {
        let part = |text: &'static str, random: &mut Random| -> Vec<u8> {
            let bytes = text.as_bytes();
            let from = random.below(bytes.len());
            bytes[from..from + 1 + random.below(bytes.len() - from)].to_vec()
        };
        let piece = match random.below(18) {
            0..6 => tagged(model, random.of(&WORDS)),
            6 => tagged(model, random.of(tags)),
            7 | 8 => spelled(model, random.of(tags).as_bytes()),
            9 => spelled(model, &part(random.of(tags), random)),
            10 => spelled(model, &part(random.of(&WORDS), random)),
            11 => tagged(model, &call(format, "weather", random.of(&WORDS))),
            12 => tagged(model, &call(format, "tide", "x")),
            13 => {
                let call = call(format, random.of(&["weather", "tide"]), "x");
                spelled(model, call.as_bytes())
            }
            14 if muse => tagged(model, "<|eom|><|start|>assistant to=user<|message|>"),
            14 if thinks && at > 0 => tagged(model, "</think>"),
            16 | 17 => {
                let (key, value, _) = VALUES[random.below(VALUES.len())];
                let text = valued(format, key, value);
                // Whole, or as far as the last of its tokens that is kept.
                let ids = tagged(model, &text);
                let kept = if random.below(2) == 0 {
                    ids.len()
                } else {
                    1 + random.below(ids.len())
                };
                ids[..kept].to_vec()
            }
            _ => tagged(model, " word and"),
        };
        ids.extend(piece);
    }
    // And often an end inside something held back.
    let held = ["</thi", "<tool_ca", "\n\n<｜DSML｜ ca", "\n", "<", "a wo"];
    match random.below(8) {
        0 => ids.extend(spelled(model, random.of(&held).as_bytes())),
        1 => ids.extend(tagged(model, "<tool_call>\n<func")),
        2 => ids.extend(tagged(model, "\n\n<｜DSML｜ calls>\n")),
        3 => ids.extend(spelled(model, &"東".as_bytes()[..2])),
        _ => {}
    }
    let ends = model.codec().eos_token_ids();
    ids.retain(|id| !ends.contains(id));
    ids
}

/// Random answers, as many as `EIDOLA_TEST_HOSTILE_ANSWERS` says.
fn random(dev: &DevModel, seeds: Range<u64>) {
    let model = dev.loaded();
    let many = std::env::var("EIDOLA_TEST_HOSTILE_ANSWERS").ok();
    let seeds = many.map_or(seeds, |n| 0..n.parse().unwrap());
    let mut seen = Seen::default();
    for seed in seeds {
        let mut random = Random(seed);
        let efforts = match model.codec().format().can_go_without_reasoning() {
            true => [Some("high"), Some("high"), Some("none"), None],
            false => [Some("high"), Some("high"), Some("low"), None],
        };
        let effort = efforts[random.below(4)];
        let thinks = match effort {
            None => model.codec().format() != PromptFormat::Qwen35,
            effort => effort == Some("high"),
        };
        let stops = ["</think>", "\n\n", "e", "<tool", "a word", "</thi", "東"];
        let stop = (random.below(3) == 0).then(|| random.of(&stops));
        let asked = request(dev, effort, stop);
        let mut ids = hostile(&model, &mut random, thinks);
        if random.below(2) == 0 {
            ids.push(eos(&model));
        }
        if !ids.is_empty() {
            hold(&model, &asked, &ids, 1, &mut seen);
        }
    }
    eprintln!("{}: {seen:?}", dev.id);
    assert!(seen.resumed > 100 && seen.continuable > 100, "{seen:?}");
    assert!(seen.warned > 5 && seen.warned_at_end > 3, "{seen:?}");
}

macro_rules! held {
    ($($name:ident: $dev:ident;)*) => {$(
        mod $name {
            use super::*;

            #[test]
            fn what_came_before_the_event_resumes() {
                written(&$dev);
            }

            #[test]
            fn what_came_before_the_event_resumes_in_random_answers() {
                random(&$dev, 0..60);
            }
        }
    )*};
}

held! {
    mimo: MIMO;
    deepseek: DEEPSEEK;
    qwen38: QWEN;
    qwen35: QWEN35;
    qwen4: QWEN4;
    muse: MUSE;
}

/// **An answer that goes on with text its model's tokenizer rewrites says so before it
/// says anything**: no text it adds can be resumed from with it.
#[test]
fn an_answer_to_text_that_does_not_come_back_says_so_at_once() {
    for (dev, composes) in [
        (&QWEN, true),
        (&QWEN35, true),
        (&QWEN4, false),
        (&MIMO, true),
    ] {
        let model = dev.loaded();
        let mut asked = request(dev, Some("none"), None);
        let begun = json!({
            "type": "message", "role": "assistant", "content": "A cafe\u{301}", "status": "incomplete",
        });
        asked["input"].as_array_mut().unwrap().push(begun);
        let said = say(&model, &asked, &tagged(&model, " or two"), Finish::Length);
        let at_once = composes.then_some(0);
        assert_eq!(said.warning(), at_once, "{}: {:?}", dev.id, said.events);
        assert_eq!(said.continuable, Some(!composes), "{}", dev.id);
    }
}

/// A token whose text is given out but for an end that is held: the event is between the
/// two when a length ends the answer there.
#[test]
fn the_event_is_between_a_last_token_and_what_it_left_held() {
    for dev in [&MIMO, &DEEPSEEK, &QWEN, &QWEN35] {
        let model = dev.loaded();
        let asked = request(dev, Some("none"), None);
        let held = tagged(&model, " <");
        assert_eq!(held.len(), 1, "{}", dev.id);
        let ids = [tagged(&model, "Let me look."), held].concat();
        let said = say(&model, &asked, &ids, Finish::Length);
        let text = |events: &[Event]| told(kept(&asked, events))[0].2.clone();
        assert_eq!(
            text(&said.events[..said.warning().unwrap()]),
            "Let me look. "
        );
        assert_eq!(text(&said.events), "Let me look. <");
    }
}

/// The event is where the answer's own text stops coming back, not before: after the text
/// ahead of a call, a control token or half a tag, and before the rest.
#[test]
fn the_event_is_just_before_what_makes_it_true() {
    for dev in [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4] {
        let model = dev.loaded();
        let format = model.codec().format();
        let asked = request(dev, Some("none"), None);
        let sunny = tagged(&model, &call(format, "weather", "Oslo"));
        let compact = tagged(&model, &valued(format, "days", "1e3"));
        let half = match format {
            PromptFormat::DeepSeekV41 => "<｜DSML｜ ca",
            _ => "</tool_ca",
        };
        let held = match format {
            // Its tags are tokens, and a spelled one is only text.
            PromptFormat::Qwen4 => None,
            PromptFormat::DeepSeekV41 => Some(half),
            _ => Some("<tool_ca"),
        };
        let stray = spelled(&model, &[0xff]);
        let mut cases = vec![
            (sunny, !format.continues_unfinished()),
            (compact, true),
            (stray, true),
            (tagged(&model, " more"), false),
        ];
        cases.extend(held.map(|held| (spelled(&model, held.as_bytes()), true)));
        for (more, warns) in cases {
            let ids = [tagged(&model, "Let me look."), more].concat();
            let said = say(&model, &asked, &ids, Finish::Length);
            assert_eq!(
                said.warning().is_some(),
                warns,
                "{}: {:?}",
                dev.id,
                said.events
            );
            let before = kept(&asked, &said.events[..said.resumable()]);
            let text = before[0]["content"].as_str().unwrap();
            let all = told(kept(&asked, &said.events))[0].2.clone();
            let all = if warns { "Let me look." } else { &all };
            assert_eq!(text, all, "{}: {:?}", dev.id, said.events);
        }
    }
}
