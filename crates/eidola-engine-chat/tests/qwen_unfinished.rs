//! Qwen3.8 and Qwen3.5 answers cut off in a tool call: how the calls before the cut are
//! written, what of the raw text after them is a control token, and which cuts go on from
//! the ids that were sampled.

use std::io::Read;
use std::path::PathBuf;
use std::sync::LazyLock;

use eidola_engine_chat::qwen::{ChatTemplate, RenderOptions, TemplateKind};
use eidola_engine_chat::replay::{Codec, TurnLengths};
use eidola_engine_chat::{
    ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, Prompt, StopCause,
    Tokenizer, ToolSchemas, json,
};
use proptest::prelude::*;
use serde_json::{Value, json};
use unicode_normalization_alignments::UnicodeNormalization;

struct Model {
    template: ChatTemplate,
    tokenizer: Tokenizer,
}

static MODELS: LazyLock<[Model; 2]> = LazyLock::new(|| {
    [
        ("qwen", ChatFormat::Qwen3_8),
        ("qwen35", ChatFormat::Qwen3_5),
    ]
    .map(|(dir, format)| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(dir);
        let mut tokenizer = Vec::new();
        let packed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
        flate2::read::GzDecoder::new(packed.as_slice())
            .read_to_end(&mut tokenizer)
            .unwrap();
        let eos = std::fs::read(dir.join(format.eos_config_file())).unwrap();
        Model {
            template: ChatTemplate::from_model_dir(&dir).unwrap(),
            tokenizer: Tokenizer::for_format(format, &tokenizer, &eos).unwrap(),
        }
    })
});

fn options() -> RenderOptions {
    RenderOptions {
        enable_thinking: Some(true),
        ..RenderOptions::default()
    }
}

/// A conversation that ends with an assistant's `calls`, its `content` before them.
fn asked(calls: &[Value], content: &str) -> ChatInput {
    let messages = json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": "r", "content": content, "tool_calls": calls},
    ]);
    ChatInput::from_json(&messages.to_string(), None).unwrap()
}

fn call(name: &str, arguments: &Value) -> Value {
    json!({"id": "c", "type": "function",
        "function": {"name": name, "arguments": arguments.to_string()}})
}

impl Model {
    fn unfinished(&self, calls: &[Value], content: &str, raw: &str) -> Prompt {
        self.template
            .render_unfinished(&asked(calls, content), &options(), raw)
            .unwrap()
            .prompt
    }

    /// The added tokens of `ids`, each with the byte of their text it starts at.
    fn added(&self, ids: &[u32]) -> Vec<(usize, String)> {
        let mut at = 0;
        let mut found = Vec::new();
        for id in ids {
            let (bytes, added) = self.tokenizer.token(*id).unwrap();
            if added {
                found.push((at, String::from_utf8(bytes.to_vec()).unwrap()));
            }
            at += bytes.len();
        }
        found
    }

    fn text_of(&self, ids: &[u32]) -> Vec<u8> {
        let bytes = ids.iter().map(|id| self.tokenizer.token(*id).unwrap().0);
        bytes.flatten().copied().collect()
    }

    fn config(&self, thinking: bool, tools: Option<ToolSchemas>) -> OutputConfig {
        match self.template.kind() {
            TemplateKind::Qwen3_8 => OutputConfig::qwen3_8(Some(thinking), tools),
            TemplateKind::Qwen3_5 => OutputConfig::qwen3_5(Some(thinking), tools),
        }
    }

    /// The parser of `ids`, a new answer's without reasoning, when it ends.
    fn read(&self, ids: &[u32], cause: StopCause) -> OutputParser {
        let config = self.config(false, Some(tools()));
        let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
        for id in ids {
            parser.push_token(&self.tokenizer, *id).unwrap();
        }
        parser.finish(cause);
        parser
    }
}

/// `f`, whose `s` is a string, and the rest what they are.
fn tools() -> ToolSchemas {
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {
            "s": {"type": "string"}, "n": {"type": "number"}, "b": {"type": "boolean"},
            "o": {"type": "object"},
        },
    }}}]);
    ToolSchemas::from_tools(&json::parse(&tools.to_string()).unwrap())
}

fn block(parameters: &str) -> String {
    format!("<tool_call>\n<function=f>\n{parameters}</function>\n</tool_call>")
}

fn parameter(name: &str, value: &str) -> String {
    format!("<parameter={name}>\n{value}\n</parameter>\n")
}

/// Any text a call may hold, and what may be taken for the format's own.
fn text() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        prop::sample::select(vec![
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</parameter>",
            "<|im_end|>",
            "</think>",
            "\n",
            " ",
            "\u{1c}",
            "é",
            "e\u{301}",
            "東",
            "True",
            "{\"a\": 1}",
            "\"",
            "\\",
            "<",
            ">",
        ])
        .prop_map(str::to_string),
        any::<char>().prop_map(String::from),
        "[a-z]{1,6}",
    ];
    prop::collection::vec(piece, 0..5).prop_map(|pieces| pieces.concat())
}

fn value() -> impl Strategy<Value = Value> {
    let leaf = prop_oneof![
        Just(Value::Null),
        any::<bool>().prop_map(Value::from),
        any::<i64>().prop_map(Value::from),
        any::<u64>().prop_map(Value::from),
        any::<f64>().prop_map(Value::from),
        (-1000i32..1000).prop_map(|n| Value::from(f64::from(n) / 8.0)),
        text().prop_map(Value::from),
    ];
    leaf.prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..3).prop_map(Value::from),
            prop::collection::btree_map(text(), inner, 0..3)
                .prop_map(|members| Value::Object(members.into_iter().collect())),
        ]
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 600, failure_persistence: None, ..ProptestConfig::default() })]

    /// The calls of an answer that goes on are written as the model's template writes an
    /// earlier answer's, to the byte, and the same of it is request data.
    #[test]
    fn calls_are_written_as_the_template_writes_them(
        given in prop::collection::vec(
            (text(), prop::collection::btree_map(text(), value(), 0..4)), 1..4),
    ) {
        let calls: Vec<Value> = given
            .iter()
            .map(|(name, arguments)| call(name, &json!(arguments)))
            .collect();
        for model in MODELS.iter() {
            let closed = model.template.render_prompt(&asked(&calls, "c"), &options()).unwrap();
            let open = model.unfinished(&calls, "c\n\n", "");
            let (_, closed_calls) = closed.text().split_once("</think>\n\nc\n\n").unwrap();
            let (_, open_calls) = open.text().split_once("</think>c\n\n").unwrap();
            prop_assert_eq!(closed_calls.strip_suffix("<|im_end|>\n").unwrap(), open_calls);
            let data = |prompt: &Prompt, calls: &str, end: &str| -> Vec<bool> {
                let from = prompt.text().len() - calls.len();
                let held = |at: usize| prompt.data_spans().iter().any(|span| span.contains(&at));
                (from..prompt.text().len() - end.len()).map(held).collect()
            };
            prop_assert_eq!(
                data(&closed, closed_calls, "<|im_end|>\n"),
                data(&open, open_calls, "")
            );
        }
    }
}

const PIECES: &[&str] = &[
    "<tool_call>",
    "<tool_call>",
    "</tool_call>",
    "<function=f>",
    "<parameter=s>",
    "</parameter>",
    "</function>",
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<tool_",
    "call>",
    "\n",
    " ",
    "\u{1c}",
    "\u{a0}",
    "x",
    "é",
    "東",
];

proptest! {
    #![proptest_config(ProptestConfig { cases: 4000, failure_persistence: None, ..ProptestConfig::default() })]

    /// **Raw text places one control token at most**, whatever it is and whatever lengths
    /// come with it: a `<tool_call>` that begins it after nothing but whitespace, which the
    /// model itself may write there. Everything else in it is ordinary ids, and what comes
    /// before it is what it is without.
    #[test]
    fn raw_text_places_no_control_token_but_the_one_that_opens_a_call(
        pieces in prop::collection::vec(prop::sample::select(PIECES), 0..8),
        lengths in prop::option::of(prop::collection::vec(1u8..24, 1..40)),
        called in any::<bool>(),
    ) {
        // Python's whitespace, by the characters here.
        let space = |c: char| matches!(c, '\n' | ' ' | '\u{1c}' | '\u{a0}');
        const TAG: &str = "<tool_call>";
        let raw = pieces.concat();
        let begun = raw.trim_start_matches(space);
        let at = raw.len() - begun.len();
        let calls = called.then(|| call("f", &json!({"s": "x"})));
        // The text's own: its tag's name whole, and the rest in bytes.
        let own = begun.starts_with(TAG).then(|| {
            let mut lengths = vec![1; at];
            lengths.push(TAG.len() as u8);
            lengths.resize(raw.len() - TAG.len() + 1, 1);
            lengths
        });
        for model in MODELS.iter() {
            let encoded = |raw: &str, lengths: Option<Vec<u8>>| {
                let prompt = model.unfinished(calls.as_slice(), "c", raw);
                let turn = TurnLengths { unfinished: lengths, ..TurnLengths::default() };
                let ids = model.tokenizer.encode_prompt_as_sampled(&prompt, &[turn], usize::MAX);
                ids.unwrap().unwrap()
            };
            let before = model.added(&encoded("", None));
            let start = model.unfinished(calls.as_slice(), "c", "").text().len();
            for lengths in [None, lengths.clone(), own.clone()] {
                let ids = encoded(&raw, lengths.clone());
                let text = model.text_of(&ids);
                prop_assert_eq!(&text[start..], raw.as_bytes());
                let found = model.added(&ids);
                let expected = begun.starts_with(TAG).then(|| (start + at, TAG.to_string()));
                let expected = before.iter().cloned().chain(expected);
                prop_assert_eq!(found, Vec::from_iter(expected), "{:?} {:?}", raw, lengths);
            }
        }
    }
}

/// An answer cut off after a call goes on where the template writes the call back as it was
/// sampled, and one cut off in a call wherever what it holds is text. Where one does not,
/// that is known by the time what makes it so is given out.
#[test]
fn what_resumes() {
    let fine = block(&parameter("s", "x"));
    let open = fine
        .strip_suffix("\n</parameter>\n</function>\n</tool_call>")
        .unwrap();
    let with = |name: &str, value: &str| block(&parameter(name, value));
    // The text, and whether it goes on with Qwen3.8's template and with Qwen3.5's.
    let both = |text: String, resumes: bool| (text, [resumes; 2]);
    let cases: Vec<(String, [bool; 2])> = vec![
        both(fine.clone(), true),
        both(format!("So.\n\n{fine}"), true),
        both(format!("So.{fine}"), true),
        both(open.to_string(), true),
        both(format!("So.\n\n{open}"), true),
        both("<tool_call>".into(), true),
        // Space after a call, another, and anything else.
        both(format!("{fine}\n"), true),
        both(format!("{fine} \n\t"), true),
        both(format!("{fine}\nB"), false),
        both(format!("{fine}\n{fine}"), true),
        both(format!("{fine}\n{open}"), true),
        both(format!("{fine}\n{fine}\n{open}"), true),
        // Other space before a call is part of it until it closes, and then lost.
        both(format!("{fine}{fine}"), false),
        both(format!("{fine}\n\n{fine}"), false),
        both(format!("{fine}\n\n{open}"), true),
        both(format!("{fine}{open}"), true),
        // Values as the templates write them, and not.
        both(with("n", "1"), true),
        both(with("n", "1.5"), true),
        both(with("n", "1.50"), false),
        both(with("n", "1e3"), false),
        both(with("o", "{\"a\": [1, \"é\", true], \"b\": null}"), true),
        both(with("o", "{\"a\":1}"), false),
        both(with("o", "{\n  \"a\": 1\n}"), false),
        both(with("o", "{\"a\": \"\\u00e9\"}"), false),
        (with("b", "true"), [true, false]),
        (with("b", "True"), [false, true]),
        both(with("s", ""), true),
        both(with("s", "\nx\n\n"), true),
        both(block(&parameter("s", "x").replace(">\nx", ">x")), false),
        both(block(&format!("{0}{0}", parameter("s", "x"))), false),
        // No parameters, and more than the call is written back as.
        both(block(""), true),
        both(block("\n"), false),
        both(
            fine.replace("</tool_call>", "</function>\n</tool_call>"),
            false,
        ),
        // Blocks that are no calls.
        both(fine.replace("=f>", "=g>"), false),
        both("<tool_call>\n</tool_call>".into(), false),
        // A control token in a call, whatever it is.
        both(with("s", "a<think>b"), false),
        both(open.replace("\nx", "\na<tool_call>b"), false),
        // Text that the prompt would compose, in a value and with the markup.
        both(with("s", "cafe\u{301}"), false),
        both(open.replace("\nx", "\ncafe\u{301}"), false),
        both(with("s", "caf\u{e9}"), true),
        both(with("s", "q\u{301}"), true),
        both(open.replace(">\nx", ">\u{338}x"), false),
    ];
    for (at, model) in MODELS.iter().enumerate() {
        for (text, expected) in &cases {
            let case = format!("{:?} {text:?}", model.template.kind());
            let expected = expected[at];
            // Of ids that say this text, which encoding it would compose.
            let ids = sampled(model, text);
            let parser = model.read(&ids, StopCause::MaxTokens);
            assert_eq!(parser.resumes_exactly(), expected, "{case}");
            assert_eq!(parser.is_severed(), !expected, "{case}");
            if let Some(raw) = parser.unfinished() {
                assert!(text.ends_with(raw), "{case}");
            }
            // Not at an ending of any other kind.
            let parser = model.read(&ids, StopCause::EndOfSequence);
            assert!(!parser.resumes_exactly() && parser.unfinished().is_none());
            // And when.
            let config = model.config(false, Some(tools()));
            let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
            let mut calls = 0;
            let last = text.matches("</tool_call>").count();
            for id in ids {
                let given = parser.push_token(&model.tokenizer, id).unwrap();
                calls += given.tool_calls.len();
                if !given.tool_calls.is_empty() && calls == last && !text.ends_with('B') {
                    assert_eq!(parser.is_severed(), !expected, "{case}");
                }
            }
        }

        // What followed a call is kept whole, though it does not come back.
        let more = format!("\n\n{}", open.replace("\nx", "\ncafe\u{301}"));
        let parser = model.read(
            &sampled(model, &format!("{fine}{more}")),
            StopCause::MaxTokens,
        );
        assert_eq!(parser.unfinished(), Some(&more[..]));
        assert!(!parser.resumes_exactly());

        // Tags out of ordinary tokens are read as tags, and do not come back.
        let spelled = |text: &str| -> Vec<u32> {
            let of = |byte| model.tokenizer.ordinary_token(&[byte]).unwrap();
            text.bytes().map(of).collect()
        };
        for text in [&fine[..], open] {
            let parser = model.read(&spelled(text), StopCause::MaxTokens);
            assert!(!parser.resumes_exactly(), "{text:?}");
        }
        let (begun, end) = fine.split_at(fine.len() - "</tool_call>".len());
        let closed = [sampled(model, begun), spelled(end)].concat();
        let parser = model.read(&closed, StopCause::MaxTokens);
        assert!(!parser.resumes_exactly());
        // Half a character of a value.
        let half = [
            sampled(model, open.strip_suffix('x').unwrap()),
            spelled("é")[..1].to_vec(),
        ]
        .concat();
        assert!(!model.read(&half, StopCause::MaxTokens).resumes_exactly());
    }
}

/// `text` in the ids its parts encode to, those that would compose in bytes, and its tags
/// as their tokens.
fn sampled(model: &Model, text: &str) -> Vec<u32> {
    let composed: String = text.chars().nfc().map(|(c, _)| c).collect();
    if composed == text {
        return model.tokenizer.encode(text).unwrap();
    }
    let mut ids = Vec::new();
    for c in text.split_inclusive('>') {
        let (before, tag) = c.rfind('<').map_or((c, ""), |at| c.split_at(at));
        let named = model.tokenizer.token_to_id(tag);
        let before = if named.is_some() { before } else { c };
        let of = |byte| model.tokenizer.ordinary_token(&[byte]).unwrap();
        ids.extend(before.bytes().map(of));
        ids.extend(named);
    }
    ids
}

/// Right after the reasoning nothing has begun, which is somewhere to go on from; before
/// anything was sampled is not. A call that ended the reasoning in the place of its tag
/// does not come back.
#[test]
fn an_empty_raw_text_follows_the_reasoning() {
    for model in MODELS.iter() {
        let cut = |text: &str, thinking: bool| {
            let config = model.config(thinking, Some(tools()));
            let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
            for id in model.tokenizer.encode(text).unwrap() {
                parser.push_token(&model.tokenizer, id).unwrap();
            }
            parser.finish(StopCause::MaxTokens);
            let raw = parser.unfinished().map(str::to_string);
            (raw, parser.resumes_exactly())
        };
        assert_eq!(cut("r</think>", true), (Some(String::new()), true));
        assert_eq!(cut("</think>", true), (Some(String::new()), true));
        assert_eq!(cut("r", true), (None, true));
        assert_eq!(cut("", true), (None, false));
        assert_eq!(cut("", false), (None, false));
        let fine = block(&parameter("s", "x"));
        assert!(cut(&format!("r</think>{fine}"), true).1);
        assert!(!cut(&format!("r{fine}"), true).1);
        assert!(!cut(&format!("r{}", &fine[..fine.len() - 30]), true).1);
    }
}

/// A parser that goes on from a raw text gives what one that read all of it does; where
/// the text is no call, or no calls are read, it is text, and comes back no more.
#[test]
fn a_parser_goes_on_from_raw_text() {
    for model in MODELS.iter() {
        let goes_on = |raw: &str, rest: &str, tools: Option<ToolSchemas>, after_calls: bool| {
            let config = model.config(true, tools).continuing_in(Some("content"));
            let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
            let mut given = parser.resume(raw, after_calls);
            let before = parser.is_severed();
            for id in sampled(model, rest) {
                let next = parser.push_token(&model.tokenizer, id).unwrap();
                given.content.push_str(&next.content);
                given.tool_calls.extend(next.tool_calls);
            }
            let (last, _) = parser.finish(StopCause::MaxTokens);
            given.content.push_str(&last.content);
            let calls = given.tool_calls.len();
            (given.content, calls, parser.resumes_exactly(), before)
        };
        let fine = block(&parameter("s", "x"));
        let called = (String::new(), 1, true, false);
        for tag in ["_call>", "=f>", "=s>\nx", "</parameter>", "</function>\n"] {
            let (raw, rest) = fine.split_at(fine.find(tag).unwrap() + tag.len());
            assert_eq!(goes_on(raw, rest, Some(tools()), false), called);
            // After a call, with what comes between the two.
            let next = format!("\n{raw}");
            assert_eq!(goes_on(&next, rest, Some(tools()), true), called);
            assert!(!goes_on(raw, rest, Some(tools()), true).2);
            // No tools: the tag is a control token in the prompt, and text here.
            let (text, calls, resumes, severed) = goes_on(raw, rest, None, false);
            assert_eq!(
                (&text[..], calls, resumes, severed),
                (&fine[..], 0, false, true)
            );
        }
        // Composed with the end of the raw text.
        let (raw, rest) = fine.split_at(fine.find("\n</parameter").unwrap());
        let raw = raw.replace('x', "cafe");
        assert!(goes_on(&raw, rest, Some(tools()), false).2);
        let rest = format!("\u{301}{rest}");
        assert!(!goes_on(&raw, &rest, Some(tools()), false).2);

        let nothing = (String::new(), 0, true, false);
        let text = ("So.".to_string(), 0, true, false);
        assert_eq!(goes_on("", "So.", Some(tools()), false), text);
        assert_eq!(goes_on("", &fine, Some(tools()), false), called);
        assert_eq!(goes_on("", "", Some(tools()), true), nothing);
        assert_eq!(goes_on("\n", "", Some(tools()), true), nothing);
        assert_eq!(
            goes_on("\n", &fine, Some(tools()), true),
            (String::new(), 1, true, false)
        );
        for tools in [Some(tools()), None] {
            assert!(!goes_on("", "So.", tools.clone(), true).2);
        }
    }
}

/// The prompt goes on from the turn's texts as they were given out, and the last message
/// must be an assistant's, with calls its template takes.
#[test]
fn raw_text_follows_the_turn_as_it_was() {
    let fine = block(&parameter("s", "x"));
    let given = call("f", &json!({"s": "x"}));
    for model in MODELS.iter() {
        let opened = |calls: &[Value], content: &str, raw: &str| {
            let input = asked(calls, content);
            let open = model.template.render_unfinished(&input, &options(), raw);
            let open = open.unwrap();
            let field = open.prompt.text()[open.field].to_string();
            (open.prompt.into_text(), field)
        };
        let (header, _) = opened(&[], "", "");
        assert!(header.ends_with("<|im_start|>assistant\n<think>\nr</think>"));
        assert_eq!(
            opened(&[], " c\n", "raw"),
            (format!("{header} c\nraw"), " c\n".into())
        );
        let calls = [given.clone(), given.clone()];
        assert_eq!(
            opened(&calls, " c\n", "\n"),
            (format!("{header} c\n{fine}\n{fine}\n"), String::new())
        );
        // Arguments of an empty string, where the template takes them, are none.
        let mut none = given.clone();
        none["function"]["arguments"] = "".into();
        let open = (model.template).render_unfinished(&asked(&[none], ""), &options(), "");
        match model.template.kind() {
            TemplateKind::Qwen3_8 => {
                let text = open.unwrap().prompt.into_text();
                assert_eq!(text, format!("{header}{}", block("")));
            }
            TemplateKind::Qwen3_5 => assert!(open.is_err()),
        }
        let q = json!({"role": "user", "content": "q"});
        let called = |call: Value| json!([q, {"role": "assistant", "tool_calls": [call]}]);
        for messages in [
            json!([q]),
            json!([{"role": "assistant", "content": "a"}]),
            json!([q, {"role": "assistant", "tool_calls": 1}]),
            called(json!({"function": {"arguments": {}}})),
            called(json!({"function": {"name": "f", "arguments": "[]"}})),
            called(json!({"function": {"name": "f", "arguments": "{"}})),
            called(json!({"function": {"name": "f", "arguments": 1}})),
        ] {
            let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
            let open = model.template.render_unfinished(&input, &options(), "");
            assert!(open.is_err(), "{messages}");
        }
    }
}
