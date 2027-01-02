//! The pinned Muse Glimmer 1.5 tokenizer and prompt corpus, shared by its tests.

#![allow(dead_code)]

use std::io::Read;
use std::path::PathBuf;
use std::sync::OnceLock;

use eidola_common::items::{Content, Incomplete, Item, Phase, Role, TokenLengths};
use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::muse::{
    self, Begun, EncodeOptions, Finished, MusePrompt, OutputParser, Part, ReasoningEffort,
};
use eidola_engine_chat::replay::Codec as _;
use eidola_engine_chat::{ChatFormat, PrefixedCallIds, StopCause, Tokenizer};
use serde_json::Value;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/muse")
}

/// The pinned tokenizer: the committed copies, or the model directory named by
/// `EIDOLA_MUSE_MODEL_DIR`. Loaded once per test binary.
pub fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let format = ChatFormat::MuseGlimmer1_5;
        if let Some(dir) = std::env::var_os("EIDOLA_MUSE_MODEL_DIR") {
            return Tokenizer::for_format_from_model_dir(format, &PathBuf::from(dir)).unwrap();
        }
        let compressed = std::fs::read(fixtures().join("tokenizer.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut json)
            .unwrap();
        let eos = std::fs::read(fixtures().join(format.eos_config_file())).unwrap();
        Tokenizer::for_format(format, &json, &eos).unwrap()
    })
}

/// A conversation with the reference's prompt for it.
pub struct Case {
    pub name: String,
    pub items: Vec<Item>,
    pub tools: Option<Json>,
    pub options: EncodeOptions,
    pub prompt: String,
    /// What the released template writes, where that is another text.
    pub template: Option<String>,
    pub ids: Vec<u32>,
}

impl Case {
    pub fn encode(&self, items: &[Item]) -> MusePrompt {
        muse::encode(items, self.tools.as_ref(), &self.options).unwrap()
    }
}

pub fn corpus() -> Vec<Case> {
    let text = std::fs::read_to_string(fixtures().join("encoding_cases.json")).unwrap();
    let corpus: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        corpus["meta"]["tokenizer_sha256"].as_str(),
        Some(tokenizer().sha256())
    );
    let string = |value: &Value| value.as_str().map(str::to_string);
    corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: string(&case["name"]).unwrap(),
            items: serde_json::from_value(case["items"].clone()).unwrap(),
            tools: case["tools"]
                .as_str()
                .map(|text| json::parse(text).unwrap()),
            options: EncodeOptions {
                reasoning_effort: case["effort"]
                    .as_str()
                    .map_or_else(Default::default, |name| {
                        ReasoningEffort::level(name).unwrap()
                    }),
                ..EncodeOptions::default()
            },
            prompt: string(&case["prompt"]).unwrap(),
            template: string(&case["template"]),
            ids: serde_json::from_value(case["ids"].clone()).unwrap(),
        })
        .collect()
}

/// The prompt's ids.
pub fn ids(prompt: &MusePrompt) -> Vec<u32> {
    tokenizer()
        .encode_runs_as_sampled(&prompt.prompt, &prompt.lengths, usize::MAX)
        .unwrap()
        .unwrap()
}

/// The ids of `text` as ordinary tokens, split where `picks` says: each token is the
/// longest or the shortest there is, or one between.
pub fn sampled(text: &str, picks: &[usize]) -> Vec<u32> {
    let ordinary = |bytes: &[u8]| {
        let id = tokenizer().encode(std::str::from_utf8(bytes).ok()?).ok()?;
        (id.len() == 1 && !tokenizer().is_added(id[0])).then(|| id[0])
    };
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        let found: Vec<(usize, u32)> = rest
            .char_indices()
            .map(|(at, c)| at + c.len_utf8())
            .take(12)
            .filter_map(|end| Some((end, ordinary(&rest.as_bytes()[..end])?)))
            .collect();
        if found.is_empty() {
            // A character of several tokens: as it is encoded.
            let (own, after) = rest.split_at(first.len_utf8());
            ids.extend(tokenizer().encode(own).unwrap());
            rest = after;
            continue;
        }
        let (end, id) = found[picks[ids.len() % picks.len()] % found.len()];
        ids.push(id);
        rest = &rest[end..];
    }
    ids
}

/// `bytes`, an ordinary token to each.
pub fn bytewise(bytes: &[u8]) -> Vec<u32> {
    let id = |byte: &u8| tokenizer().ordinary_token(&[*byte]).unwrap();
    bytes.iter().map(id).collect()
}

pub fn lengths(ids: &[u32]) -> Option<TokenLengths> {
    TokenLengths::from_lengths(
        ids.iter()
            .map(|id| tokenizer().token_bytes(*id).unwrap().len()),
    )
}

pub fn with_tokens(item: &Item, given: Option<TokenLengths>) -> Item {
    let mut item = item.clone();
    match &mut item {
        Item::Message { tokens, .. }
        | Item::Reasoning { tokens, .. }
        | Item::FunctionCall { tokens, .. }
        | Item::Unfinished { tokens, .. } => *tokens = given,
        _ => {}
    }
    item
}

/// The ids of `text`, in which every control token's name is that token. The rest is
/// encoded as it would be, or, with `picks`, each message's own text is [`sampled`] and
/// only the headers are not.
pub fn written(text: &str, picks: Option<&[usize]>) -> Vec<u32> {
    let t = tokenizer();
    let Some(picks) = picks else {
        return t.encode(text).unwrap();
    };
    let message = t.token_to_id(muse::MESSAGE).unwrap();
    let mut out: Vec<u32> = Vec::new();
    let mut run = Vec::new();
    let flush = |run: &mut Vec<u32>, out: &mut Vec<u32>| {
        if out.last() == Some(&message) {
            let text = t.decode(run, false).unwrap();
            out.extend(sampled(&text, picks));
        } else {
            out.append(run);
        }
        run.clear();
    };
    for id in t.encode(text).unwrap() {
        if t.is_added(id) {
            flush(&mut run, &mut out);
            out.push(id);
        } else {
            run.push(id);
        }
    }
    flush(&mut run, &mut out);
    out
}

/// An answer as it is given out, the way a node puts its parts together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Answer {
    pub items: Vec<Item>,
    pub reason: Option<eidola_engine_chat::FinishReason>,
    /// How many ids had been read when the parser first said that it was severed.
    pub severed: Option<usize>,
    pub resumes: bool,
    open: bool,
}

impl Answer {
    /// One that goes on with `last`, the item its request continues.
    pub fn continuing(last: Option<&Item>) -> Answer {
        let item = last.filter(|item| item.status().is_some());
        Answer {
            open: item.is_some(),
            items: item.cloned().into_iter().collect(),
            ..Answer::default()
        }
    }

    fn take(&mut self, parts: Vec<Part>) {
        for part in parts {
            let starts = !matches!(part, Part::Text(_) | Part::End(_));
            assert_ne!(starts, self.open, "{part:?} after {:?}", self.items);
            match part {
                Part::Reasoning => self.items.push(Item::Reasoning {
                    content: String::new(),
                    status: None,
                    tokens: None,
                }),
                Part::Message(phase) => self.items.push(Item::Message {
                    role: Role::Assistant,
                    content: Content::Text(String::new()),
                    phase,
                    status: None,
                    tokens: None,
                }),
                Part::Text(more) => {
                    assert!(!more.is_empty());
                    match self.items.last_mut() {
                        Some(
                            Item::Reasoning { content: text, .. }
                            | Item::Message {
                                content: Content::Text(text),
                                ..
                            },
                        ) => text.push_str(&more),
                        other => panic!("text in {other:?}"),
                    }
                    continue;
                }
                Part::End(said) => {
                    let Some(Item::Message { status, .. } | Item::Reasoning { status, .. }) =
                        self.items.last_mut()
                    else {
                        panic!("no item ends");
                    };
                    *status = None;
                    if let Some(Item::Message { phase, .. }) = self.items.last_mut() {
                        assert!(said.is_some() && (phase.is_none() || *phase == said));
                        *phase = said;
                    } else {
                        assert_eq!(said, None);
                    }
                    self.open = false;
                    continue;
                }
                Part::Call { call, namespace } => {
                    self.items.push(Item::FunctionCall {
                        call_id: call.id,
                        name: call.name,
                        arguments: call.arguments,
                        namespace,
                        tokens: None,
                    });
                    continue;
                }
            }
            self.open = true;
        }
    }
}

/// Reads `ids` by a parser that goes on from `prompt`, which is `last` at its end, and
/// what it gives out put together.
pub fn read(
    prompt: &MusePrompt,
    last: Option<&Item>,
    tools: Option<&Json>,
    ids: &[u32],
    cause: StopCause,
) -> Answer {
    let t = tokenizer();
    let begun = Begun::after(t, prompt, &self::ids(prompt));
    let schemas = tools.map(|tools| muse::tool_schemas(Some(tools)).unwrap());
    let calls = PrefixedCallIds(format!("call-{}-", self::ids(prompt).len()));
    let mut parser = OutputParser::new(t, begun, schemas, calls).unwrap();
    let mut answer = Answer::continuing(last);
    answer.take(parser.opening());
    for (at, &id) in ids.iter().enumerate() {
        answer.take(parser.push_token(t, id).unwrap());
        assert!(!parser.resumes_exactly(), "only an ending resumes");
        assert!(parser.is_severed() || answer.severed.is_none());
        if parser.is_severed() && answer.severed.is_none() {
            answer.severed = Some(at + 1);
        }
    }
    let in_text = answer.open;
    let Finished {
        parts,
        reason,
        unfinished,
    } = parser.finish(cause);
    answer.take(parts);
    assert!(!answer.open);
    answer.reason = Some(reason);
    answer.resumes = parser.resumes_exactly();
    let cut = cause == StopCause::MaxTokens;
    assert_eq!(answer.resumes, cut && !parser.is_severed());
    if cut && in_text {
        assert_eq!(unfinished, None);
        if let Some(Item::Message { status, .. } | Item::Reasoning { status, .. }) =
            answer.items.last_mut()
        {
            *status = Some(Incomplete::Incomplete);
        }
    }
    if let Some(content) = unfinished {
        assert!(cut && (answer.resumes || !content.is_empty()));
        answer.items.push(Item::Unfinished {
            content,
            tokens: None,
        });
    }
    answer
}

/// An item's text, and for a message how it was said.
pub fn said(item: &Item) -> (Option<Phase>, String) {
    match item {
        Item::Message { content, phase, .. } => (*phase, content.texts().collect()),
        Item::Reasoning { content, .. } | Item::Unfinished { content, .. } => {
            (None, content.clone())
        }
        Item::FunctionCall {
            name, arguments, ..
        } => (None, format!("{name}{arguments}")),
        Item::FunctionCallOutput { .. } => (None, String::new()),
    }
}
