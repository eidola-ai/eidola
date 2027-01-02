//! An answer of Qwen3.8 or Qwen3.5 that was cut off goes on exactly where it
//! stopped, or is said not to.
//!
//! The model's template trims an answer and closes it, so the continued prompt
//! is the prompt the answer was given to with what the model wrote after it
//! (`qwen::ChatTemplate::render_continued`). What is held here, for an answer cut
//! after any of its tokens, however they split its text: where the parser says
//! the cut can be continued, that prompt is the first one and the tokens sampled,
//! and what follows is parsed into what the uncut answer would have been. An answer
//! cut in a call, after one or right after its reasoning goes on from its raw text
//! (`render_unfinished`).

use std::io::Read;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::OnceLock;

use eidola_common::engine_protocol::ContinueField;
use eidola_engine_chat::qwen::{ChatTemplate, ContinuedPrompt, RenderOptions, TemplateKind};
use eidola_engine_chat::replay::{Slot, TurnLengths, last_turn, sampled_lengths};
use eidola_engine_chat::{
    ChatError, ChatFormat, ChatInput, Detokenizer, OutputConfig, OutputParser, PrefixedCallIds,
    StopCause, Tokenizer, ToolSchemas, json as chat_json,
};
use proptest::prelude::*;
use serde_json::{Value, json};

const TOOLS: &str = r#"[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]"#;

/// A model's template and tokenizer.
struct Model {
    template: ChatTemplate,
    tokenizer: Tokenizer,
}

fn model(kind: TemplateKind) -> &'static Model {
    static MODELS: [OnceLock<Model>; 2] = [OnceLock::new(), OnceLock::new()];
    let (at, dir, format) = match kind {
        TemplateKind::Qwen3_8 => (0, "qwen", ChatFormat::Qwen3_8),
        TemplateKind::Qwen3_5 => (1, "qwen35", ChatFormat::Qwen3_5),
    };
    MODELS[at].get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(dir);
        let mut json = Vec::new();
        let compressed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
        flate2::read::GzDecoder::new(compressed.as_slice())
            .read_to_end(&mut json)
            .unwrap();
        let eos = std::fs::read(dir.join(format.eos_config_file())).unwrap();
        Model {
            template: ChatTemplate::from_model_dir(&dir).unwrap(),
            tokenizer: Tokenizer::for_format(format, &json, &eos).unwrap(),
        }
    })
}

/// A request: a model, its thinking setting, whether it has tools, and the
/// messages it answers.
#[derive(Clone)]
struct Request {
    model: &'static Model,
    thinking: Option<bool>,
    tools: bool,
    messages: Vec<Value>,
}

/// What an answer gave out.
#[derive(Clone, Debug, Default, PartialEq)]
struct Said {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    /// The raw text it was cut off in.
    raw: Option<String>,
}

impl Said {
    /// The answer of which `self` came first and `rest`, which begins with what its raw
    /// text became, after.
    fn then(&self, rest: &Said) -> Said {
        Said {
            reasoning: format!("{}{}", self.reasoning, rest.reasoning),
            content: format!("{}{}", self.content, rest.content),
            calls: [&self.calls[..], &rest.calls].concat(),
            raw: rest.raw.clone(),
        }
    }

    /// The field a client continues: the answer once there is any.
    fn field(&self) -> ContinueField {
        if self.content.is_empty() {
            ContinueField::ReasoningContent
        } else {
            ContinueField::Content
        }
    }

    fn message(&self) -> Value {
        let mut message = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            let call = |(name, arguments): &(String, String)| json!({"function": {"name": name, "arguments": arguments}});
            message["tool_calls"] = self.calls.iter().map(call).collect();
        }
        message
    }
}

impl Request {
    fn kind(&self) -> TemplateKind {
        self.model.template.kind()
    }

    fn thinks(&self) -> bool {
        self.kind().thinks(self.thinking)
    }

    fn options(&self) -> RenderOptions {
        RenderOptions {
            add_generation_prompt: true,
            enable_thinking: self.thinking,
            ..RenderOptions::default()
        }
    }

    fn input(&self, last: Option<Value>) -> ChatInput {
        let messages: Vec<Value> = self.messages.iter().cloned().chain(last).collect();
        ChatInput::from_json(
            &Value::from(messages).to_string(),
            self.tools.then_some(TOOLS),
        )
        .unwrap()
    }

    /// The prompt it is rendered to.
    fn prompt(&self) -> (String, Vec<u32>) {
        let prompt = self
            .model
            .template
            .render_prompt(&self.input(None), &self.options())
            .unwrap();
        let ids = self.model.tokenizer.encode_prompt(&prompt).unwrap();
        (prompt.into_text(), ids)
    }

    fn continued(&self, said: &Said) -> ContinuedPrompt {
        let (input, options) = (self.input(Some(said.message())), self.options());
        let template = &self.model.template;
        match &said.raw {
            Some(raw) => template.render_unfinished(&input, &options, raw),
            None => template.render_continued(&input, &options, said.field()),
        }
        .unwrap()
    }

    /// Parses output: a new answer's, or what goes on from `before`. The verdict is
    /// as a node reads it, from the text and the added tokens sampled.
    fn parse(&self, before: Option<&Said>, ids: &[u32]) -> (Said, bool) {
        let tools = self
            .tools
            .then(|| ToolSchemas::from_tools(&chat_json::parse(TOOLS).unwrap()));
        let mut config = match self.kind() {
            TemplateKind::Qwen3_8 => OutputConfig::qwen3_8(self.thinking, tools),
            TemplateKind::Qwen3_5 => OutputConfig::qwen3_5(self.thinking, tools),
        };
        if let Some(before) = before {
            let continued = self.continued(before);
            let existing = &continued.prompt.text()[continued.field];
            let field = match before.raw {
                Some(_) => ContinueField::Content,
                None => before.field(),
            };
            config = config.continuing_after(field.field(), existing);
        }
        let tokenizer = &self.model.tokenizer;
        let mut parser = OutputParser::of_tokens(config, PrefixedCallIds("call_".into()));
        let mut detok = Detokenizer::new(true);
        let (mut said, mut decoded) = (Said::default(), 0);
        let resumed = before.and_then(|before| {
            let raw = before.raw.as_ref()?;
            decoded = raw.len();
            Some(parser.resume(raw, !before.calls.is_empty()))
        });
        let mut give = |delta: eidola_engine_chat::ChatDelta| {
            said.reasoning.push_str(&delta.reasoning_content);
            said.content.push_str(&delta.content);
            let calls = delta.tool_calls.into_iter();
            said.calls.extend(calls.map(|c| (c.name, c.arguments)));
        };
        resumed.into_iter().for_each(&mut give);
        for &id in ids {
            let text = detok.push(tokenizer, id).unwrap();
            decoded += text.len();
            if tokenizer.is_special(id) {
                parser.sever();
            } else if tokenizer.is_added(id) {
                let len = tokenizer.token_bytes(id).unwrap().len();
                parser.added_token(decoded - len..decoded);
            }
            if detok.is_lossy() {
                parser.sever();
            }
            give(parser.push_text(&text));
        }
        let rest = detok.finish();
        if detok.is_lossy() {
            parser.sever();
        }
        give(parser.push_text(&rest));
        give(parser.finish(StopCause::MaxTokens).0);
        let exact = parser.resumes_exactly();
        assert_eq!(exact, !parser.is_severed());
        said.raw = parser.unfinished().map(str::to_string);
        (said, exact)
    }

    /// Holds that going on from `said`, which `sampled` gave out, is going on from
    /// the first prompt and `sampled`.
    fn goes_on_from(&self, said: &Said, sampled: &[u32]) {
        let tokenizer = &self.model.tokenizer;
        let (prompt, ids) = self.prompt();
        let cut = tokenizer.decode(sampled, false).unwrap();
        let continued = self.continued(said);
        let text = continued.prompt.text();
        assert_eq!(text, format!("{prompt}{cut}"));
        assert_eq!(
            &text[continued.field],
            match (&said.raw, said.field()) {
                (Some(_), _) if !said.calls.is_empty() => "",
                (Some(_), _) | (None, ContinueField::Content) => &said.content,
                (None, ContinueField::ReasoningContent) => &said.reasoning,
            }
        );

        // Without token lengths: the same control tokens, and the same bytes.
        let whole = [&ids[..], sampled].concat();
        let plain = tokenizer.encode_prompt(&continued.prompt).unwrap();
        let added = |ids: &[u32]| -> Vec<u32> {
            let added = ids.iter().filter(|id| tokenizer.is_added(**id));
            added.copied().collect()
        };
        assert_eq!(added(&plain), added(&whole));
        assert_eq!(tokenizer.decode(&plain, false).unwrap(), text);

        // With those its check finds: the same tokens.
        let start = last_turn(tokenizer, &whole).unwrap();
        let held = ids.len() - start;
        let lengths = sampled_lengths(tokenizer, &continued.prompt, &whole[start..], held, &|| {
            false
        })
        .unwrap()
        .expect("the turn is what was sampled");
        let mut turn = TurnLengths::default();
        for (slot, lengths) in lengths {
            match slot {
                Slot::Reasoning => turn.reasoning = Some(lengths),
                Slot::Content => turn.content = Some(lengths),
                Slot::Call(at) => {
                    turn.calls.resize(at + 1, None);
                    turn.calls[at] = Some(lengths);
                }
                Slot::Unfinished => turn.unfinished = Some(lengths),
            }
        }
        let answers = self.messages.iter().filter(|m| m["role"] == "assistant");
        let mut turns = vec![TurnLengths::default(); answers.count()];
        turns.push(turn);
        let replayed = tokenizer
            .encode_prompt_as_sampled(&continued.prompt, &turns, usize::MAX)
            .unwrap();
        assert_eq!(replayed.unwrap(), whole);
    }

    /// Whether what `sampled` gives out can be sent back and gone on from, said from
    /// the sampled tokens themselves.
    fn can_go_on(&self, sampled: &[u32]) -> bool {
        let tokenizer = &self.model.tokenizer;
        let bytes: Vec<u8> = sampled
            .iter()
            .flat_map(|id| tokenizer.token_bytes(*id).unwrap().to_vec())
            .collect();
        let Ok(text) = String::from_utf8(bytes) else {
            return false;
        };
        let inside = |tag: &str| (1..tag.len()).any(|k| text.ends_with(&tag[..k]));
        let reasoning = self.thinks() && !text.contains("</think>");
        // After its calls, one newline between two, whitespace or another's beginning; and
        // before one, no more than the beginning of its tag.
        let calls = || match text.rsplit_once("</tool_call>") {
            Some((before, after)) => {
                let begun = after.trim_start();
                before
                    .replace("</tool_call>\n<tool_call>", "")
                    .matches("<tool_call>")
                    .count()
                    == 1
                    && (begun.is_empty()
                        || "<tool_call>".starts_with(begun)
                        || begun.starts_with("<tool_call>"))
            }
            None => text.contains("<tool_call>") || !inside("<tool_call>"),
        };
        !text.is_empty()
            && !(reasoning && inside("</think>"))
            && !(reasoning && inside("<think>") && "<think>".starts_with(&text))
            && (!self.tools || calls())
    }
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

/// Both models, thinking and not, with and without tools, answering a first message,
/// a later one and a tool's result.
fn requests() -> Vec<Request> {
    let call = json!({"function": {"name": "bash", "arguments": {"command": "ls"}}});
    let first = vec![user("Explain the tides.")];
    let later = vec![
        json!({"role": "system", "content": "Be brief."}),
        user("Hi"),
        json!({"role": "assistant", "reasoning_content": "Greet.\n", "content": "\n\nHello. "}),
        user("And the tides?"),
        json!({"role": "assistant", "reasoning_content": " Look.\n", "content": "", "tool_calls": [call]}),
        json!({"role": "tool", "content": "tides.txt\n"}),
    ];
    let mut out = Vec::new();
    for (kind, settings) in [
        (TemplateKind::Qwen3_8, [None, Some(false)]),
        (TemplateKind::Qwen3_5, [Some(true), None]),
    ] {
        for thinking in settings {
            for (tools, messages) in [(false, &first), (true, &later)] {
                out.push(Request {
                    model: model(kind),
                    thinking,
                    tools,
                    messages: messages.clone(),
                });
            }
        }
    }
    out
}

/// What a model writes as the reasoning and the answer, their whitespace its own.
const ANSWERS: [(&str, &str); 6] = [
    (
        "The moon pulls.\n",
        "\n\nThe tides follow the moon. 潮汐主要由月球引起。",
    ),
    (
        "\n\n  First:\n\n    x = [\n        1,\n  ",
        "\n\n```python\nx = [\n        1,\n\n\n    ]\n```\n\nüber 東京  \n",
    ),
    // No newline where the template writes one, and more than it writes.
    ("Short.", "Straight on."),
    (" \n\n\n", "\n\n\n\n \t Late. 🦀👩‍🚀\r\n"),
    ("", "\n\nNo reasoning."),
    ("a < b, </thin and <tool", "\n\n<tool and </think"),
];

/// The tokens of `(reasoning, content)` as `request`'s model writes them, in the ids
/// its text encodes to or, with `bytes`, with every third of them one a byte.
fn sampled(request: &Request, (reasoning, content): (&str, &str), bytes: bool) -> Vec<u32> {
    let tokenizer = &request.model.tokenizer;
    let mut ids = Vec::new();
    if request.thinks() {
        ids.extend(tokenizer.encode(reasoning).unwrap());
        ids.push(tokenizer.token_to_id("</think>").unwrap());
    }
    ids.extend(tokenizer.encode(content).unwrap());
    if bytes {
        ids = in_bytes(tokenizer, &ids);
    }
    ids
}

fn in_bytes(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<u32> {
    let byte = |b: u8| byte_ids(tokenizer)[usize::from(b)];
    let split = |(at, &id): (usize, &u32)| -> Vec<u32> {
        if at % 3 != 0 || tokenizer.is_added(id) {
            return vec![id];
        }
        let bytes = tokenizer.token_bytes(id).unwrap();
        bytes.iter().map(|b| byte(*b)).collect()
    };
    ids.iter().enumerate().flat_map(split).collect()
}

/// The token of each byte.
fn byte_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    let mut ids = vec![0; 256];
    for id in 0..tokenizer.vocab_size() as u32 {
        if let (false, Some([b])) = (tokenizer.is_added(id), tokenizer.token_bytes(id)) {
            ids[usize::from(*b)] = id;
        }
    }
    ids
}

/// An answer cut after any of its tokens goes on exactly where it can be told to, and
/// only then.
#[test]
fn an_answer_cut_after_any_token_goes_on_or_is_said_not_to() {
    let (mut on, mut off) = (0, 0);
    for request in requests() {
        for answer in ANSWERS {
            for bytes in [false, true] {
                let ids = sampled(&request, answer, bytes);
                let (whole, _) = request.parse(None, &ids);
                for cut in 0..=ids.len() {
                    let (said, exact) = request.parse(None, &ids[..cut]);
                    let text = request.model.tokenizer.decode(&ids[..cut], false).unwrap();
                    assert_eq!(exact, request.can_go_on(&ids[..cut]), "{text:?}");
                    if !exact {
                        off += 1;
                        continue;
                    }
                    on += 1;
                    request.goes_on_from(&said, &ids[..cut]);
                    let (rest, _) = request.parse(Some(&said), &ids[cut..]);
                    assert_eq!(said.then(&rest), whole, "{text:?}");
                }
            }
        }
    }
    assert!(on > 1000 && off > 50, "{on} went on, {off} did not");
}

/// A continued answer cut again, in the same text or the next, goes on from both parts
/// as from one: wherever the two cuts are.
#[test]
fn an_answer_cut_twice_goes_on_as_if_cut_once() {
    let mut twice = [0; 3];
    for request in requests() {
        for answer in [ANSWERS[1], ANSWERS[3]] {
            let ids = sampled(&request, answer, false);
            for first in 1..ids.len() {
                let (said, true) = request.parse(None, &ids[..first]) else {
                    continue;
                };
                for second in first + 1..=ids.len() {
                    let (more, exact) = request.parse(Some(&said), &ids[first..second]);
                    let joined = said.then(&more);
                    // As the uncut answer would be judged there.
                    assert_eq!((joined.clone(), exact), request.parse(None, &ids[..second]));
                    if exact {
                        request.goes_on_from(&joined, &ids[..second]);
                        let at = match (said.field(), joined.field()) {
                            (ContinueField::ReasoningContent, ContinueField::ReasoningContent) => 0,
                            (ContinueField::ReasoningContent, ContinueField::Content) => 1,
                            (ContinueField::Content, _) => 2,
                        };
                        twice[at] += 1;
                    }
                }
            }
        }
    }
    assert!(twice.iter().all(|n| *n > 100), "{twice:?}");
}

/// An answer that went on in its content is checked without its reasoning, which was the
/// request's: the rest of the turn is found in the tokens it had all the same.
#[test]
fn an_answer_that_went_on_is_checked_by_its_content_alone() {
    for request in requests() {
        let tokenizer = &request.model.tokenizer;
        let ids = sampled(&request, ANSWERS[1], true);
        let (_, prompt) = request.prompt();
        let first = ids.len() - 5;
        let (said, true) = request.parse(None, &ids[..first]) else {
            panic!("the cut goes on");
        };
        assert_eq!(said.field(), ContinueField::Content);
        let (more, true) = request.parse(Some(&said), &ids[first..]) else {
            panic!("and so does the whole");
        };
        let content = said.then(&more).content;
        let alone = Request {
            messages: vec![user("q")],
            ..request.clone()
        }
        .continued(&Said {
            content: content.clone(),
            ..Said::default()
        });
        let whole = [&prompt[..], &ids].concat();
        let start = last_turn(tokenizer, &whole).unwrap();
        let held = prompt.len() + first - start;
        let lengths = sampled_lengths(tokenizer, &alone.prompt, &whole[start..], held, &|| false)
            .unwrap()
            .expect("the turn is what was sampled");
        let [(Slot::Content, lengths)] = &lengths[..] else {
            panic!("the content's lengths: {lengths:?}");
        };
        let total: usize = lengths.iter().map(|length| usize::from(*length)).sum();
        let header = if request.thinks() { "" } else { "\n\n" };
        assert_eq!(total, header.len() + content.len());
    }
}

/// A cut before a call, inside it, after it, in the next and after both goes on, and once
/// cut there, cut again; one in text after a call does not.
#[test]
fn an_answer_goes_on_through_its_calls() {
    const CALL: &str = "<tool_call>\n<function=bash>\n<parameter=command>\nls -l \"é\"\n\n</parameter>\n</function>\n</tool_call>";
    for request in requests().into_iter().filter(|request| request.tools) {
        for content in ["\n\nChecking.\n\n", "", "\n\n", " \n"] {
            for bytes in [false, true] {
                let text = format!("{content}{CALL}\n{CALL}\n");
                let ids = sampled(&request, ("Look.\n", &text), bytes);
                let (whole, exact) = request.parse(None, &ids);
                assert!(exact && whole.calls.len() == 2 && whole.raw.as_deref() == Some("\n"));
                let more = [&ids[..], &request.model.tokenizer.encode("and").unwrap()].concat();
                assert!(!request.parse(None, &more).1, "text after a call");
                let mut in_calls = 0;
                for cut in 1..ids.len() {
                    let (said, exact) = request.parse(None, &ids[..cut]);
                    assert_eq!(exact, request.can_go_on(&ids[..cut]), "{cut} {said:?}");
                    if !exact {
                        continue;
                    }
                    in_calls += usize::from(said.raw.is_some());
                    request.goes_on_from(&said, &ids[..cut]);
                    let (rest, _) = request.parse(Some(&said), &ids[cut..]);
                    assert_eq!(said.then(&rest), whole, "{cut}");
                    for second in cut + 1..ids.len() {
                        let (more, exact) = request.parse(Some(&said), &ids[cut..second]);
                        let joined = said.then(&more);
                        let once = request.parse(None, &ids[..second]);
                        assert_eq!((joined, exact), once, "{cut}, {second}");
                    }
                }
                assert!(in_calls > 30, "{in_calls}");
            }
        }
    }
}

/// A control token the model sampled where the continued prompt has text, and one it
/// spelled out where the prompt has the token, are not gone on from.
#[test]
fn control_tokens_sampled_as_text_or_spelled_out_do_not_go_on() {
    for request in requests().into_iter().filter(|request| !request.tools) {
        let tokenizer = &request.model.tokenizer;
        let token = |name: &str| tokenizer.token_to_id(name).unwrap();
        let spelled = |text: &str| -> Vec<u32> {
            let ids = byte_ids(tokenizer);
            text.bytes().map(|b| ids[usize::from(b)]).collect()
        };
        let answer = sampled(&request, ("Yes.\n", "\n\nIt is"), false);
        assert!(request.parse(None, &answer).1);
        for name in [
            "<think>",
            "</think>",
            "<tool_call>",
            "<tool_response>",
            "<|im_start|>",
        ] {
            let more = spelled(" so");
            let sampled = [&answer[..], &[token(name)], &more].concat();
            assert!(!request.parse(None, &sampled).1, "{name} sampled");
            let text = [&answer[..], &spelled(name), &more].concat();
            let (said, exact) = request.parse(None, &text);
            assert!(exact, "{name} spelled out in the answer");
            request.goes_on_from(&said, &text);
        }
        if request.thinks() {
            let text = [spelled("Yes.\n</think>\n\nIt is")].concat();
            assert!(!request.parse(None, &text).1, "`</think>` spelled out");
            let twice = [&[token("<think>")][..], &answer].concat();
            assert!(!request.parse(None, &twice).1, "`<think>` again");
        }
    }
}

/// The tokenizers compose a prompt's text (NFC), so an answer with text that changes is
/// not gone on from: in the reasoning, in the answer, or composed across an earlier cut.
#[test]
fn text_a_prompt_would_normalize_does_not_go_on() {
    for request in requests() {
        let tokenizer = &request.model.tokenizer;
        let bytes = byte_ids(tokenizer);
        let raw =
            |text: &str| -> Vec<u32> { text.bytes().map(|b| bytes[usize::from(b)]).collect() };
        let end = tokenizer.token_to_id("</think>").unwrap();
        let ids = |reasoning: &str, content: &str| {
            let thought = [raw(reasoning), vec![end]].concat();
            let thought = if request.thinks() {
                thought
            } else {
                Vec::new()
            };
            [thought, raw(content)].concat()
        };
        for (content, exact) in [
            ("caf\u{e9} now", true),
            ("cafe\u{301} now", false),
            ("cafe\u{301}", false),
            ("\u{1100}\u{1161}", false),
            ("\u{ac00}", true),
            // A mark nothing composes with.
            ("q\u{301} now", true),
        ] {
            assert_eq!(
                request.parse(None, &ids("r", content)).1,
                exact,
                "{content:?}"
            );
            if request.thinks() {
                let reasoned = request.parse(None, &ids(content, "a")).1;
                assert_eq!(reasoned, exact, "{content:?}");
                assert_eq!(request.parse(None, &raw(content)).1, exact, "{content:?}");
            }
            // What is refused is what comes back as other bytes.
            let (said, _) = request.parse(None, &ids("r", content));
            let prompt = request.continued(&said).prompt;
            let back = tokenizer.encode_prompt(&prompt).unwrap();
            let same = tokenizer.decode(&back, false).unwrap() == prompt.text();
            assert_eq!(same, exact, "{content:?}");
        }
        let (said, exact) = request.parse(None, &ids("r", "cafe"));
        assert!(exact);
        for (more, exact) in [
            ("\u{301}", false),
            ("\u{301} now", false),
            (" \u{301}", true),
        ] {
            assert_eq!(request.parse(Some(&said), &raw(more)).1, exact, "{more:?}");
        }
    }
}

/// Nothing a continued message holds becomes a control token, and its whitespace and its
/// `</think>` are its own: neither is read as the template reads an earlier answer's.
#[test]
fn a_continued_message_is_data() {
    for request in requests() {
        let tokenizer = &request.model.tokenizer;
        let added = |said: &Said| -> Vec<u32> {
            let ids = tokenizer
                .encode_prompt(&request.continued(said).prompt)
                .unwrap();
            ids.into_iter()
                .filter(|id| tokenizer.is_added(*id))
                .collect()
        };
        let said = |reasoning: &str, content: &str| Said {
            reasoning: reasoning.into(),
            content: content.into(),
            ..Said::default()
        };
        let names: Vec<String> = (0..tokenizer.vocab_size() as u32)
            .filter(|id| tokenizer.is_added(*id))
            .map(|id| String::from_utf8(tokenizer.token_bytes(id).unwrap().to_vec()).unwrap())
            .collect();
        assert!(names.len() > 20);
        for name in &names {
            let spelled = format!("{name} a{name}");
            for (held, plain) in [
                (said(&spelled, ""), said("w", "")),
                (said(&spelled, &spelled), said("w", "w")),
                (said("", &spelled), said("", "w")),
            ] {
                // Reasoning does not go on with the thinking off.
                if held.content.is_empty() && request.thinking == Some(false) {
                    continue;
                }
                assert_eq!(added(&held), added(&plain), "{name}");
                let text = request.continued(&held).prompt.into_text();
                assert!(text.ends_with(&spelled), "{name}");
            }
        }
        // Text that only meets the prompt's own to spell one.
        let edge = said("</think", "/think>");
        assert_eq!(added(&edge), added(&said("w", "w")));
    }
}

/// The think block follows the message where the setting does not say: open for a
/// message that reasons, and as the setting has it for one that does not.
#[test]
fn the_thinking_is_open_for_a_message_that_reasons() {
    let request = |kind, thinking| Request {
        model: model(kind),
        thinking,
        tools: false,
        messages: vec![user("q")],
    };
    let tail = |request: &Request, message: Value, field| {
        let rendered = request.model.template.render_continued(
            &request.input(Some(message)),
            &request.options(),
            field,
        );
        let text = rendered.unwrap().prompt.into_text();
        text.split_once("q<|im_end|>\n<|im_start|>assistant\n")
            .unwrap()
            .1
            .to_string()
    };
    use ContinueField::{Content, ReasoningContent};
    let answer = json!({"role": "assistant", "content": [{"type": "text", "text": " A"}, {"type": "text", "text": "B "}]});
    let both = json!({"role": "assistant", "reasoning_content": "R\n", "content": "A"});
    let reasoning = json!({"role": "assistant", "reasoning_content": "R ", "content": null});
    for (kind, on, off) in [
        (TemplateKind::Qwen3_8, None, Some(false)),
        (TemplateKind::Qwen3_5, Some(true), None),
    ] {
        let (on, off) = (request(kind, on), request(kind, off));
        assert_eq!(tail(&on, answer.clone(), Content), "<think>\n</think> AB ");
        assert_eq!(
            tail(&off, answer.clone(), Content),
            "<think>\n\n</think>\n\n AB "
        );
        for request in [&on, &off] {
            assert_eq!(
                tail(request, both.clone(), Content),
                "<think>\nR\n</think>A"
            );
        }
        assert_eq!(
            tail(&on, reasoning.clone(), ReasoningContent),
            "<think>\nR "
        );
    }
    let unset = request(TemplateKind::Qwen3_5, None);
    assert_eq!(tail(&unset, reasoning, ReasoningContent), "<think>\nR ");
}

#[test]
fn a_message_that_cannot_go_on_is_refused() {
    use ContinueField::{Content, ReasoningContent};
    let call = json!([{"function": {"name": "bash", "arguments": {}}}]);
    for kind in [TemplateKind::Qwen3_8, TemplateKind::Qwen3_5] {
        let template = &model(kind).template;
        let refused = |messages: Value, thinking, field| {
            let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
            let options = RenderOptions {
                enable_thinking: thinking,
                ..RenderOptions::default()
            };
            match template.render_continued(&input, &options, field) {
                Ok(_) => None,
                Err(
                    ChatError::InvalidInput(why)
                    | ChatError::Template(why)
                    | ChatError::UnsupportedContent(why),
                ) => Some(why),
                Err(other) => panic!("{other}"),
            }
        };
        let q = user("q");
        let text = json!({"role": "assistant", "content": "A"});
        assert_eq!(refused(json!([q, text]), None, Content), None);
        for (messages, field, why) in [
            (json!([q]), Content, "not an assistant's"),
            (
                json!([q, {"role": "tool", "content": "A"}]),
                Content,
                "not an assistant's",
            ),
            (
                json!([q, {"role": "assistant", "content": "A", "tool_calls": call}]),
                Content,
                "has tool calls",
            ),
            (
                json!([q, {"role": "assistant", "content": null}]),
                Content,
                "no content",
            ),
            (json!([q, text]), ReasoningContent, "no reasoning"),
            (
                json!([q, {"role": "assistant", "reasoning_content": "R", "content": "A"}]),
                ReasoningContent,
                "it has content",
            ),
            (
                json!([q, {"role": "assistant", "reasoning_content": 1, "content": "A"}]),
                Content,
                "not a string",
            ),
            (
                json!([q, {"role": "assistant", "content": [{"type": "image", "text": "A"}, 1]}]),
                Content,
                "is an image",
            ),
            (json!([]), Content, "must not be empty"),
            (json!([text]), Content, "must not be empty"),
            (
                json!([{"role": "system", "content": "s"}, text]),
                Content,
                "No user query",
            ),
        ] {
            let said = refused(messages.clone(), None, field);
            let said = said.unwrap_or_else(|| panic!("{messages} went on"));
            assert!(said.contains(why), "{messages}: {said}");
        }
        let reasoning = json!([q, {"role": "assistant", "reasoning_content": "R"}]);
        assert_eq!(
            refused(reasoning.clone(), Some(true), ReasoningContent),
            None
        );
        assert!(refused(reasoning, Some(false), ReasoningContent).is_some());
    }
}

const FRAGMENTS: &[&str] = &[
    "word",
    " word",
    "\n",
    "\n\n",
    "  ",
    "\t",
    "é",
    "e",
    "\u{301}",
    "日本",
    "🦀",
    "<",
    "</",
    "</think",
    "<tool_call",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=bash>",
    "</function>",
    "\u{1100}",
    "\u{1161}",
    "\u{FFFD}",
];

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::with_cases(512) })]

    /// Whatever a model writes, however it is split and wherever it is cut, twice: what
    /// is said to go on does.
    #[test]
    fn whatever_is_said_to_go_on_does(
        which in 0usize..8,
        parts in prop::collection::vec((prop::sample::select(FRAGMENTS), any::<bool>()), 1..16),
        cuts in any::<[prop::sample::Index; 2]>(),
    ) {
        let request = &requests()[which];
        let tokenizer = &request.model.tokenizer;
        let bytes = byte_ids(tokenizer);
        let mut ids = Vec::new();
        for (part, whole) in parts {
            if whole {
                ids.extend(tokenizer.encode(part).unwrap());
            } else {
                ids.extend(part.bytes().map(|b| bytes[usize::from(b)]));
            }
        }
        let Range { start: first, end: second } = {
            let [a, b] = cuts.map(|cut| cut.index(ids.len() + 1));
            a.min(b)..a.max(b)
        };
        let (whole, _) = request.parse(None, &ids);
        let (said, exact) = request.parse(None, &ids[..first]);
        if exact {
            request.goes_on_from(&said, &ids[..first]);
            let (rest, _) = request.parse(Some(&said), &ids[first..]);
            prop_assert_eq!(said.then(&rest), whole.clone());
            let (more, exact) = request.parse(Some(&said), &ids[first..second]);
            if exact {
                let joined = said.then(&more);
                request.goes_on_from(&joined, &ids[..second]);
                let (rest, _) = request.parse(Some(&joined), &ids[second..]);
                prop_assert_eq!(joined.then(&rest), whole);
            }
        }
    }
}
