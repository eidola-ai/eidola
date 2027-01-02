//! DeepSeek-V4.1 answers cut off in a block of calls: where the raw text of one has its
//! control tokens, and which cuts go on from the ids that were sampled.

use std::io::Read;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::LazyLock;

use eidola_engine_chat::deepseek::output::{call_controls, parse_complete};
use eidola_engine_chat::deepseek::{self, EncodeOptions};
use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::replay::{Codec, TurnLengths};
use eidola_engine_chat::{
    ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, StopCause, Tokenizer,
    ToolSchemas,
};
use proptest::prelude::*;
use serde_json::{Value, json};

const DSML: &str = "｜DSML｜";

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek");
    let mut tokenizer = Vec::new();
    let packed = std::fs::read(dir.join("tokenizer.json.gz")).unwrap();
    flate2::read::GzDecoder::new(packed.as_slice())
        .read_to_end(&mut tokenizer)
        .unwrap();
    let config = std::fs::read(dir.join("config.json")).unwrap();
    Tokenizer::for_format(ChatFormat::DeepSeekV4_1, &tokenizer, &config).unwrap()
});

/// A conversation that ends with an assistant's `calls`, its content before them.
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

/// The added tokens of `ids`, each with the byte of their text it starts at.
fn added(ids: &[u32]) -> Vec<(String, usize)> {
    let mut at = 0;
    let mut found = Vec::new();
    for id in ids {
        let bytes = TOKENIZER.token_bytes(*id).unwrap();
        if TOKENIZER.is_added(*id) {
            found.push((String::from_utf8(bytes.to_vec()).unwrap(), at));
        }
        at += bytes.len();
    }
    found
}

fn text_of(ids: &[u32]) -> Vec<u8> {
    let bytes = ids.iter().map(|id| TOKENIZER.token_bytes(*id).unwrap());
    bytes.flatten().copied().collect()
}

/// The ids the encoder writes an answer's `calls` in, from the block's blank line on.
fn block_ids(calls: &[Value]) -> Vec<u32> {
    let prompt = deepseek::encode(&asked(calls, ""), EncodeOptions::new(true)).unwrap();
    let ids = TOKENIZER.encode_prompt(&prompt).unwrap();
    let think = TOKENIZER.token_to_id("</think>").unwrap();
    let from = ids.iter().position(|id| *id == think).unwrap() + 1;
    ids[from..ids.len() - 1].to_vec()
}

/// Declares every tool that `text` names, where a name may itself spell a tag.
fn declaring(text: &str) -> ToolSchemas {
    const OPENS: &str = "invoke name=\"";
    let opens = text
        .match_indices(OPENS)
        .map(|(at, _)| &text[at + OPENS.len()..]);
    let names = opens.flat_map(|rest| rest.match_indices("\">").map(|(end, _)| &rest[..end]));
    let tools = names.map(|name| json!({"function": {"name": name}}));
    let tools = Value::from_iter(tools).to_string();
    ToolSchemas::from_tools(&json::parse(&tools).unwrap())
}

/// Every control token and tag a request could spell, and what the block has between them.
const PIECES: [&str; 29] = [
    "｜DSML｜",
    "<｜DSML｜",
    "</｜DSML｜",
    "<｜DSML｜ calls>",
    "</｜DSML｜ calls>",
    "<｜DSML｜ invoke name=\"f\">",
    "<｜DSML｜ invoke name=\"f\">\n",
    "<｜DSML｜ invoke",
    "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter name=\"k\" string=\"true\">",
    "<｜DSML｜ parameter name=\"k\" string=\"false\">",
    "<｜DSML｜ parameter name=\"k\">",
    "<｜DSML｜ parameter",
    "</｜DSML｜ parameter>",
    "</｜DSML｜ par",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<think>",
    "</think>",
    "<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜box｜>",
    "\n",
    "\n\n",
    "\">",
    "\" string=\"true\">",
    "x",
    "é\u{1f600}",
];

/// Whether the encoder itself writes a control token at each of `controls`: the text up
/// to the last of them, closed in one of the ways a block can go on, is calls to a reader
/// of the format, and the encoder writes those with as many control tokens.
fn is_a_beginning(raw: &str, controls: &[Range<usize>]) -> bool {
    let Some(last) = controls.last() else {
        return true;
    };
    let tails = [
        " calls>",
        " calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        " invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        " invoke>\n</｜DSML｜ calls>",
        " parameter name=\"z\" string=\"true\">v</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        " parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ];
    tails.iter().any(|tail| {
        // No parameter twice: that is no call, though the tags are in their places.
        let mut whole = String::new();
        let text = format!("{}{tail}", &raw[..last.end]);
        for (n, part) in text.split("parameter name=\"k").enumerate() {
            whole.push_str(&if n == 0 {
                String::new()
            } else {
                format!("parameter name=\"k{n}")
            });
            whole.push_str(part);
        }
        let parsed = parse_complete(&whole, &declaring(&whole));
        if !parsed.content.is_empty() {
            return false;
        }
        let calls: Vec<Value> = (parsed.calls.iter())
            .map(|(name, arguments)| json!({"function": {"name": name, "arguments": arguments}}))
            .collect();
        // A block of no calls is written as nothing; its two tags are the format's.
        let written = if calls.is_empty() {
            2
        } else {
            added(&block_ids(&calls)).len()
        };
        written == controls.len() + tail.matches(DSML).count()
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 3000, failure_persistence: None, ..ProptestConfig::default() })]

    /// **Raw text places no control token but the block's own, and those only where the
    /// encoder writes them**, whatever it spells and whatever lengths come with it: the
    /// prompt is the conversation's, then the text, byte for byte. After calls, and so
    /// where the format writes no block, it places none at all.
    #[test]
    fn raw_text_places_only_the_tags_the_format_writes(
        opened in 0..3usize,
        pieces in prop::collection::vec(prop::sample::select(&PIECES[..]), 0..14),
        lengths in prop::option::of(prop::collection::vec(1u8..24, 1..60)),
        called in any::<bool>(),
    ) {
        let opening = ["", "\n\n<｜DSML｜ calls>\n", "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"];
        let raw = opening[opened].to_string() + &pieces.concat();
        let calls = if called { vec![call("f", &json!({"a": "b"}))] } else { Vec::new() };
        let input = asked(&calls, "c");
        let encode = |raw: &str| {
            deepseek::encode_unfinished(&input, EncodeOptions::new(true), raw).unwrap()
        };
        let before = TOKENIZER.encode_prompt(&encode("")).unwrap();
        let prompt = encode(&raw);
        let controls = if called { Vec::new() } else { call_controls(&raw) };
        prop_assert!(is_a_beginning(&raw, &controls), "{:?} {:?}", raw, controls);
        // Lengths that are the text's too: each tag's name whole, and the rest in bytes.
        let mut bytes = Vec::new();
        for (at, _) in raw.bytes().enumerate() {
            match controls.iter().find(|control| control.contains(&at)) {
                Some(control) if control.start == at => bytes.push(control.len() as u8),
                Some(_) => {}
                None => bytes.push(1),
            }
        }
        for lengths in [None, lengths, Some(bytes)] {
            let turns = [TurnLengths { unfinished: lengths.clone(), ..TurnLengths::default() }];
            let ids = TOKENIZER.encode_prompt_as_sampled(&prompt, &turns, usize::MAX).unwrap().unwrap();
            let (start, whole) = (text_of(&before), text_of(&ids));
            prop_assert_eq!(&whole[..start.len()], &start[..]);
            prop_assert_eq!(&whole[start.len()..], raw.as_bytes());
            let expected: Vec<(String, usize)> = added(&before)
                .into_iter()
                .chain(controls.iter().map(|at| (DSML.to_string(), start.len() + at.start)))
                .collect();
            prop_assert_eq!(added(&ids), expected, "{:?} {:?}", raw, lengths);
        }
    }

    /// Cut after each id of a block the encoder wrote, the raw text has its control tokens
    /// where they were, but where the cut leaves a value's own `</｜DSML｜`, which reads as
    /// the closing tag's: that one only, and the parser says so of it.
    #[test]
    fn every_cut_of_a_block_reads_as_it_was_sampled(
        calls in prop::collection::vec(
            ("[a-z_]{1,8}", prop::collection::btree_map("[a-z]{1,5}", value(), 0..4)),
            1..3,
        ),
    ) {
        let calls: Vec<Value> = calls
            .iter()
            .map(|(name, arguments)| call(name, &json!(arguments)))
            .collect();
        let ids = block_ids(&calls);
        let tools = declaring(&String::from_utf8(text_of(&ids)).unwrap());
        for cut in 1..=ids.len() {
            let sampled = added(&ids[..cut]);
            let Ok(text) = String::from_utf8(text_of(&ids[..cut])) else { continue };
            let found: Vec<(String, usize)> = call_controls(&text)
                .into_iter()
                .map(|at| (DSML.to_string(), at.start))
                .collect();
            let ambiguous = found != sampled;
            if ambiguous {
                prop_assert_eq!(&found[..found.len() - 1], &sampled[..], "{:?}", text);
                let tail = &text[text.rfind("</｜DSML｜").unwrap()..];
                prop_assert!("</｜DSML｜ parameter>".starts_with(tail), "{:?}", text);
            }
            if sampled.is_empty() {
                continue;
            }
            let (parser, given) = read(&ids[..cut], Some(tools.clone()), StopCause::MaxTokens);
            prop_assert_eq!(parser.resumes_exactly(), !ambiguous, "{:?}", text);
            let whole = cut == ids.len();
            prop_assert_eq!(parser.unfinished(), Some(if whole { "" } else { &text[..] }));
            prop_assert_eq!(given, if whole { calls.len() } else { 0 });
        }
    }
}

/// An argument: text with everything a request could spell in it, or JSON.
fn value() -> impl Strategy<Value = Value> {
    let words = prop_oneof![
        3 => "[a-z {}:,0-9\n]{0,6}".prop_map(String::from),
        1 => prop::sample::select(&PIECES[..]).prop_map(String::from),
    ];
    let text = prop::collection::vec(words, 0..6).prop_map(|words| words.concat());
    // What the format cannot write as a value.
    let text = text.prop_filter("it closes itself", |text| {
        let closes = ["</｜DSML｜ parameter>", "</｜DSML｜ calls>"];
        !closes.iter().any(|tag| text.contains(tag))
    });
    (text, any::<bool>()).prop_map(|(text, plain)| match plain {
        true => json!(text),
        false => json!([text.len(), {"a": text, "b": null}]),
    })
}

/// What a parser makes of `ids`, the answer of a prompt without reasoning, and how many
/// calls it gave out.
fn read(ids: &[u32], tools: Option<ToolSchemas>, cause: StopCause) -> (OutputParser, usize) {
    let config = OutputConfig::deepseek_v4_1(false, tools);
    let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
    let mut calls = 0;
    for id in ids {
        let given = parser.push_token(&TOKENIZER, *id).unwrap();
        calls += given.tool_calls.len();
    }
    calls += parser.finish(cause).0.tool_calls.len();
    (parser, calls)
}

const NAMED: &str = "<｜DSML｜ invoke name=\"f\">\n";

fn block(inner: &str) -> String {
    format!("\n\n<｜DSML｜ calls>\n{inner}\n</｜DSML｜ calls>")
}

fn with(parameters: &str) -> String {
    block(&format!("{NAMED}{parameters}\n</｜DSML｜ invoke>"))
}

fn parameter(string: bool, value: &str) -> String {
    format!("<｜DSML｜ parameter name=\"a\" string=\"{string}\">{value}</｜DSML｜ parameter>")
}

/// Which cuts go on exactly: after calls that the encoder writes as the model did, and in
/// a block, but after no other. Where one does not, that is known by the time what makes
/// it so is given out.
#[test]
fn what_resumes() {
    let fine = with(&parameter(true, "x"));
    let open = fine.strip_suffix("lls>").unwrap();
    let cases: Vec<(String, bool)> = vec![
        (fine.clone(), true),
        (format!("So.{fine}"), true),
        (open.to_string(), true),
        (format!("So.{open}"), true),
        // Space after the block, and anything else.
        (format!("{fine}\n"), true),
        (format!("{fine}\nB"), false),
        (format!("{fine}{fine}"), false),
        (format!("{fine}{open}"), false),
        // What the format writes before a block is not there.
        (fine.trim_start().to_string(), false),
        (format!("\n{}", fine.trim_start()), false),
        // Values as the encoder writes them, and not.
        (with(&parameter(false, "1")), true),
        (with(&parameter(false, "1.0")), true),
        (
            with(&parameter(false, "{\"b\": [1, \"é\"], \"c\": null}")),
            true,
        ),
        (with(&parameter(false, "1.50")), false),
        (with(&parameter(false, "1e3")), false),
        (with(&parameter(false, "{\"b\":1}")), false),
        (with(&parameter(false, "{\n  \"b\": 1\n}")), false),
        (with(&parameter(false, "[\"\\u00e9\"]")), false),
        (with(&parameter(false, "True")), false),
        (with(&parameter(false, "x")), false),
        (with(&format!("\n{}", parameter(true, "x"))), false),
        // No parameters: with the empty line the encoder writes, and without.
        (with(""), true),
        (block(&format!("{NAMED}</｜DSML｜ invoke>")), false),
        // Blocks that are no calls, or none.
        (fine.replace("\"f\"", "\"g\""), false),
        (with(&format!("{0}\n{0}", parameter(true, "x"))), false),
        ("\n\n<｜DSML｜ calls>\n</｜DSML｜ calls>".into(), false),
        // A control token in a value, whatever it is.
        (with(&parameter(true, "a｜DSML｜b")), false),
        (with(&parameter(true, "a</think>b")), false),
        (open.replace(">x<", ">x</think><"), false),
        // Its tokenizer composes nothing.
        (with(&parameter(true, "cafe\u{301}")), true),
        (open.replace(">x<", ">cafe\u{301}<"), true),
    ];
    let tools = || Some(declaring(NAMED));
    for (text, expected) in cases {
        let ids = TOKENIZER.encode(&text).unwrap();
        let (parser, _) = read(&ids, tools(), StopCause::MaxTokens);
        assert_eq!(parser.resumes_exactly(), expected, "{text:?}");
        assert_eq!(parser.is_severed(), !expected, "{text:?}");
        // Not at an ending of any other kind.
        let (parser, _) = read(&ids, tools(), StopCause::EndOfSequence);
        assert!(!parser.resumes_exactly() && parser.unfinished().is_none());
        // And when.
        let config = OutputConfig::deepseek_v4_1(false, tools());
        let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
        for id in ids {
            let given = parser.push_token(&TOKENIZER, id).unwrap();
            if !given.tool_calls.is_empty() && !text.starts_with(&fine) {
                assert_eq!(parser.is_severed(), !expected, "{text:?}");
            }
        }
    }

    // What followed a block is kept whole, though it does not come back.
    let more = format!(" \n{open}");
    let ids = TOKENIZER.encode(&format!("{fine}{more}")).unwrap();
    let (parser, _) = read(&ids, tools(), StopCause::MaxTokens);
    assert_eq!(parser.unfinished(), Some(&more[..]));
    assert!(!parser.resumes_exactly());

    // The block's tags out of ordinary tokens are read as its tags, and do not come back.
    let spelled = |text: &str| -> Vec<u32> {
        let of = |byte| TOKENIZER.ordinary_token(&[byte]).unwrap();
        text.bytes().map(of).collect()
    };
    for text in [&fine[..], open] {
        assert!(
            !read(&spelled(text), tools(), StopCause::MaxTokens)
                .0
                .resumes_exactly()
        );
    }
    // Half a character of a value.
    let half = [
        TOKENIZER.encode(open.split_once(">x").unwrap().0).unwrap(),
        spelled(">é")[..2].to_vec(),
    ]
    .concat();
    assert!(
        !read(&half, tools(), StopCause::MaxTokens)
            .0
            .resumes_exactly()
    );
}

/// Right after the reasoning nothing has begun, which is somewhere to go on from; before
/// anything was sampled is not. A block that ended the reasoning in the place of its tag
/// does not come back.
#[test]
fn an_empty_raw_text_follows_the_reasoning() {
    let cut = |text: &str, thinking: bool| {
        let config = OutputConfig::deepseek_v4_1(thinking, Some(declaring(NAMED)));
        let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
        for id in TOKENIZER.encode(text).unwrap() {
            parser.push_token(&TOKENIZER, id).unwrap();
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
    let fine = with(&parameter(true, "x"));
    assert!(cut(&format!("r</think>{fine}"), true).1);
    assert!(!cut(&format!("r{fine}"), true).1);
    assert!(!cut(&format!("r{}", &fine[..fine.len() - 3]), true).1);
}

/// A parser that goes on from a raw text gives what one that read all of it does; where
/// the text is no block, or no calls are read, it is text, and comes back no more.
#[test]
fn a_parser_goes_on_from_raw_text() {
    let goes_on = |raw: &str, rest: &str, tools: Option<ToolSchemas>, after_calls: bool| {
        let config = OutputConfig::deepseek_v4_1(true, tools).continuing_in(Some("content"));
        let mut parser = OutputParser::new(config, PrefixedCallIds("c".into()));
        let mut given = parser.resume(raw, after_calls);
        let before = parser.is_severed();
        for id in TOKENIZER.encode(rest).unwrap() {
            let next = parser.push_token(&TOKENIZER, id).unwrap();
            given.content.push_str(&next.content);
            given.tool_calls.extend(next.tool_calls);
        }
        let (last, _) = parser.finish(StopCause::MaxTokens);
        given.content.push_str(&last.content);
        (
            given.content,
            given.tool_calls.len(),
            parser.resumes_exactly(),
            before,
        )
    };
    let tools = || Some(declaring(NAMED));
    let fine = with(&parameter(true, "x"));
    let tags = ["｜DSML｜", "x<", "parameter>", " calls>"];
    for at in tags
        .iter()
        .flat_map(|tag| fine.match_indices(tag))
        .map(|(at, tag)| at + tag.len())
    {
        let (raw, rest) = fine.split_at(at);
        assert_eq!(
            goes_on(raw, rest, tools(), false),
            (String::new(), 1, true, false)
        );
        // No tools: the tags are control tokens in the prompt, and text here.
        let (text, calls, resumes, severed) = goes_on(raw, rest, None, false);
        assert_eq!(
            (&text[..], calls, resumes, severed),
            (&fine[..], 0, false, true)
        );
    }
    assert_eq!(
        goes_on("", "So.", tools(), false),
        ("So.".into(), 0, true, false)
    );
    assert_eq!(
        goes_on("", &fine, tools(), false),
        (String::new(), 1, true, false)
    );
    assert_eq!(
        goes_on("", "", tools(), true),
        (String::new(), 0, true, false)
    );
    assert_eq!(
        goes_on("\n", "", tools(), true),
        (String::new(), 0, true, false)
    );
    for tools in [tools(), None] {
        assert!(!goes_on("", "So.", tools.clone(), true).2);
        assert!(!goes_on("", &fine, tools, true).2);
    }
    // No block: text that leaves the format at once.
    let (text, calls, resumes, _) = goes_on("\n\n<｜DSML｜ ca", "ts", tools(), false);
    assert_eq!(
        (&text[..], calls, resumes),
        ("\n\n<｜DSML｜ cats", 0, false)
    );
}

/// The prompt goes on from the turn's texts as they were given out, and the last message
/// must be the answer to one that opens a turn.
#[test]
fn raw_text_follows_the_turn_as_it_was() {
    let options = EncodeOptions::new(true);
    let given = [call("f", &json!({"a": "x"}))];
    let opened = |calls: &[Value], content: &str, raw: &str| {
        let prompt = deepseek::encode_unfinished(&asked(calls, content), options, raw).unwrap();
        prompt.into_text()
    };
    let header = opened(&[], "", "");
    assert!(header.ends_with("<｜Assistant｜><think>r</think>"));
    let fine = with(&parameter(true, "x"));
    assert_eq!(opened(&[], " c\n", "raw"), format!("{header} c\nraw"));
    assert_eq!(
        opened(&given, " c\n", "\n"),
        format!("{header} c\n{fine}\n")
    );
    for messages in [
        json!([{"role": "user", "content": "q"}]),
        json!([{"role": "assistant", "content": "a"}]),
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "a"}]),
    ] {
        let input = ChatInput {
            messages: json::parse(&messages.to_string()).unwrap(),
            tools: None,
        };
        assert!(matches!(input.messages, Json::Array(_)));
        assert!(
            deepseek::encode_unfinished(&input, options, "").is_err(),
            "{messages}"
        );
    }
}
