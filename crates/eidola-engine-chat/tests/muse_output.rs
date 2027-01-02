//! What Muse's output parser gives out, a step at a time, and when it says that the answer
//! can no longer be continued.

#[path = "support/muse.rs"]
mod support;

use eidola_common::items::{Item, Phase};
use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::muse::{self, Begun, EncodeOptions, OutputParser, Part};
use eidola_engine_chat::{FinishReason, PrefixedCallIds, StopCause};
use serde_json::json;
use support::{bytewise, ids, tokenizer, written};

fn tools() -> Json {
    let tools = r#"[
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object",
            "properties": {"s": {"type": "string"}, "v": {"type": "object"}, "n": {"type": "number"}}}}},
        {"type": "function", "namespace": "a", "function": {"name": "g"}}]"#;
    json::parse(tools).unwrap()
}

fn parser(tools: Option<&Json>) -> OutputParser {
    let question = json!([{"type": "message", "role": "user", "content": "q"}]);
    let question: Vec<Item> = serde_json::from_value(question).unwrap();
    let prompt = muse::encode(&question, tools, &EncodeOptions::default()).unwrap();
    let begun = Begun::after(tokenizer(), &prompt, &ids(&prompt));
    let schemas = tools.map(|tools| muse::tool_schemas(Some(tools)).unwrap());
    OutputParser::new(tokenizer(), begun, schemas, PrefixedCallIds("c".into())).unwrap()
}

/// What is given out of `text` in order, joined, with `!` where the parser first says
/// that it can no longer be continued: before what the same step gives out.
fn shown(text: &str, tools: Option<&Json>, cause: StopCause) -> (String, FinishReason) {
    shown_of(&written(text, None), tools, cause)
}

/// [`shown`], of ids.
fn shown_of(ids: &[u32], tools: Option<&Json>, cause: StopCause) -> (String, FinishReason) {
    let mut parser = parser(tools);
    let mut out = String::new();
    let mut severed = false;
    let mut show = |parts: Vec<Part>, now: bool| {
        if now && !std::mem::replace(&mut severed, true) {
            out.push('!');
        }
        for part in parts {
            match part {
                Part::Reasoning => out.push_str("[R "),
                Part::Message(_) => out.push_str("[M "),
                Part::Text(text) => out.push_str(&text),
                Part::End(None) => out.push(']'),
                Part::End(Some(Phase::Commentary)) => out.push_str("]c"),
                Part::End(Some(Phase::FinalAnswer)) => out.push_str("]f"),
                Part::Call { call, namespace } => {
                    assert!(call.id.starts_with('c'));
                    let within = namespace.map(|name| name + "/").unwrap_or_default();
                    out.push_str(&format!("[{within}{} {}]", call.name, call.arguments));
                }
            }
        }
    };
    for id in ids {
        let parts = parser.push_token(tokenizer(), *id).unwrap();
        show(parts, parser.is_severed());
    }
    let finished = parser.finish(cause);
    show(finished.parts, parser.is_severed());
    if let Some(text) = finished.unfinished {
        out.push_str(&format!("[U {text}]"));
    }
    (out, finished.reason)
}

/// A `<|message|>` in a tool's message names another recipient from the bytes the model
/// wrote, which need be no text: nothing before that text is touched, whether the name is
/// all there is or has a broken character, and a name that has one is nobody's.
#[test]
fn a_header_in_a_tools_message_leaves_what_is_before_it() {
    let tools = json::parse(r#"[{"type": "function", "function": {"name": "f"}}]"#).unwrap();
    let call = call("f", "");
    for (body, expected) in [
        // The whole text, after nothing and after a space.
        (&b"to=user"[..], "![M Hi]f"),
        (b" to=user", "![M Hi]f"),
        (b"A to=user", "![M A ]c[M Hi]f"),
        (b"\xff to=user", "![M \u{fffd} ]c[M Hi]f"),
        // No recipient's name: the tool's message goes on.
        (b" to=\xff", "![M  to=\u{fffd}<|message|>Hi]f"),
        (b"to=\xff", "![M to=\u{fffd}<|message|>Hi]f"),
        (b"to=f\xe6", "![M to=f\u{fffd}<|message|>Hi]f"),
        (b"\xffto=user", "![M \u{fffd}to=user<|message|>Hi]f"),
        (b"to=", "![M to=<|message|>Hi]f"),
        (b"", "![M <|message|>Hi]f"),
    ] {
        let ids = |before: &str| {
            [
                written(&format!(" to=f<|message|>{before}"), None),
                bytewise(body),
                written("<|message|>Hi<|eot|>", None),
            ]
            .concat()
        };
        let (got, _) = shown_of(&ids(""), Some(&tools), StopCause::EndOfSequence);
        assert_eq!(got, expected, "{}", body.escape_ascii());
        // A call before it is still one.
        let (got, _) = shown_of(&ids(&call), Some(&tools), StopCause::EndOfSequence);
        assert!(got.starts_with("![f {}]"), "{}: {got}", body.escape_ascii());
    }
}

/// A tag may say its message's tool twice, and a block be opened twice; nothing else that
/// the two disagree in is a call, nor a doubled name that is a tool's own.
#[test]
fn a_call_doubled_in_its_name_or_its_opening_is_one() {
    let f = || json!({"type": "function", "function": {"name": "f"}});
    let doubled = || json!({"type": "function", "function": {"name": "f.f"}});
    let within = || json!({"type": "function", "namespace": "n", "function": {"name": "f"}});
    let own = || json!({"type": "function", "namespace": "f", "function": {"name": "f"}});
    let said = |tools: &[serde_json::Value], to: &str, text: &str| {
        let tools = json::parse(&json!(tools).to_string()).unwrap();
        let text = format!(" to={to}<|message|>{text}<|eom|>");
        shown(&text, Some(&tools), StopCause::EndOfSequence).0
    };
    assert_eq!(said(&[f()], "f", &call("f.f", "")), "![f {}]");
    assert_eq!(said(&[within()], "n.f", &call("n.f.n.f", "")), "![n/f {}]");
    assert_eq!(said(&[f(), doubled()], "f.f", &call("f.f", "")), "[f.f {}]");
    for (tools, to, tag) in [
        (vec![f(), doubled()], "f", "f.f"),
        (vec![f(), own()], "f", "f.f"),
        (vec![f(), doubled()], "f.f", "f"),
        (vec![f()], "f.f", "f.f"),
        (vec![f()], "f.f", "f"),
        (vec![f()], "f", "f.f.f"),
        (vec![f()], "f", "f."),
        (vec![f()], "f", "ff"),
        (vec![f()], "f", "f.g"),
        (vec![f()], "f", "g.f"),
        (vec![within()], "n.f", "f"),
        (vec![within()], "n.f", "f.f"),
        (vec![within()], "n.f", "n.n.f"),
    ] {
        let text = call(tag, "");
        assert_eq!(
            said(&tools, to, &text),
            format!("![M {text}]c"),
            "{to} {tag}"
        );
    }

    const OPENED: &str = "<atem:function_calls>\n";
    let twice = format!("{OPENED}{}", call("f", ""));
    assert_eq!(said(&[f()], "f", &twice), "![f {}]");
    assert_eq!(
        said(&[f()], "f", &format!("{OPENED}{}", call("f.f", ""))),
        "![f {}]"
    );
    for text in [
        format!("{OPENED}{twice}"),
        format!("{twice}\n</atem:function_calls>"),
        format!("{twice} so"),
        twice.replace("\n</atem:function_calls>", ""),
        twice.replace("</atem:invoke>", ""),
    ] {
        let got = said(&[f()], "f", &text);
        assert_eq!(got, format!("![M {text}]c"));
    }
}

/// A call is given back as its tool was declared: in its namespace, or by a name that
/// has a dot itself.
#[test]
fn a_call_is_given_back_as_its_tool_was_declared() {
    let said = |tools: serde_json::Value| {
        let tools = json::parse(&tools.to_string()).unwrap();
        let text = format!(" to=n.f<|message|>{}<|eom|>", call("n.f", ""));
        shown(&text, Some(&tools), StopCause::EndOfSequence).0
    };
    let plain = json!([{"type": "function", "function": {"name": "n.f"}}]);
    assert_eq!(said(plain), "[n.f {}]");
    for namespace in [json!("n"), json!({"name": "n", "description": "d"})] {
        let function = json!({"name": "f"});
        let tool = json!({"type": "function", "namespace": namespace, "function": function});
        assert_eq!(said(json!([tool])), "[n/f {}]");
    }
}

/// In a text being given out, a broken character ends a name as it does in a header.
#[test]
fn a_broken_name_in_a_text_is_nobodys() {
    let ids = [
        written(" to=self<|message|>So to=user", None),
        bytewise(&[0xe6]),
        written("<|message|>Hi<|eot|>", None),
    ]
    .concat();
    let (got, _) = shown_of(&ids, None, StopCause::EndOfSequence);
    assert_eq!(got, "[R So to=user!\u{fffd}<|message|>Hi]");
}

/// A message says what it is as it begins, so that one whose end never comes can be sent
/// back as that.
#[test]
fn a_message_says_what_it_is_before_its_text() {
    for (header, phase) in [
        (" to=commentary", Some(Phase::Commentary)),
        (" to=user", Some(Phase::FinalAnswer)),
        (" to=nobody", None),
        ("", None),
    ] {
        let mut parser = parser(None);
        let begins = written(&format!("{header}<|message|>Hi"), None);
        let parts = begins
            .iter()
            .flat_map(|id| parser.push_token(tokenizer(), *id).unwrap());
        let parts: Vec<Part> = parts.collect();
        assert_eq!(
            parts,
            [Part::Message(phase), Part::Text("Hi".into())],
            "{header:?}"
        );
        // What nothing says is what cannot be sent back either.
        assert_eq!(parser.is_severed(), phase.is_none(), "{header:?}");
    }
}

fn call(name: &str, arguments: &str) -> String {
    format!(
        "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n{arguments}</atem:invoke>\n</atem:function_calls>"
    )
}

fn argument(name: &str, value: &str) -> String {
    format!("<atem:parameter name=\"{name}\">{value}</atem:parameter>\n")
}

const LATER: &str = "<|start|>assistant";

/// Each cause that ends what can be continued, said before what it gives out.
#[test]
fn what_does_not_come_back_is_said_first() {
    let tools = tools();
    let f = call("f", "");
    let value = |value: &str| call("f", &argument("v", value));
    let number = |value: &str| call("f", &argument("n", value));
    let cases = [
        // In the trained form nothing is said.
        (
            format!(
                " to=self<|message|>a<|eom|>{LATER} to=commentary<|message|>b<|eom|>{LATER} to=f<|message|>{f}<|eom|>{LATER} to=user<|message|>c"
            ),
            "[R a][M b]c[f {}][M c]f".to_string(),
        ),
        (
            format!(" to=a.g<|message|>{}<|eom|>", call("a.g", "")),
            "[a/g {}]".into(),
        ),
        (
            format!(" to=f<|message|>{}<|eom|>", value("{\"a\": [1, null]}")),
            "[f {\"v\": {\"a\": [1, null]}}]".into(),
        ),
        (
            format!(" to=f<|message|>{}<|eom|>", number("1.5")),
            "[f {\"n\": 1.5}]".into(),
        ),
        // An answer that ended with its call does not go on after it.
        (format!(" to=f<|message|>{f}<|eot|>"), "![f {}]".into()),
        // A call that is written otherwise from its arguments.
        (
            format!(" to=f<|message|>{}", value("{\"a\":1}")),
            "![f {\"v\": {\"a\": 1}}]".into(),
        ),
        (
            format!(" to=f<|message|>{}", number("1.50")),
            "![f {\"n\": 1.5}]".into(),
        ),
        (format!(" to=f<|message|>{f}\n"), "![f {}]".into()),
        // An answer after which the turn goes on.
        (
            format!(" to=user<|message|>a<|eom|>{LATER} to=self<|message|>b"),
            "[M a!]f[R b]".into(),
        ),
        // A message that says nothing.
        (
            format!(" to=self<|message|><|eom|>{LATER} to=user<|message|>b"),
            "![M b]f".into(),
        ),
        // No end of a message before the next.
        (
            format!(" to=self<|message|>a{LATER} to=user<|message|>b"),
            "[R a!][M b]f".into(),
        ),
        (
            " to=self<|message|>a to=user<|message|>b".into(),
            "[R a to=user!][M b]f".into(),
        ),
        (
            format!(" to=self<|message|>a to=f<|message|>{f}"),
            "[R a to=f!][f {}]".into(),
        ),
        // Headers.
        (" to=rm<|message|>a".into(), "![M a]f".into()),
        (" to=rm<|message|>a<|eom|>".into(), "![M a]c".into()),
        ("<|message|>a".into(), "![M a]f".into()),
        ("to=user<|message|>a".into(), "![M a]f".into()),
        (" to=user <|message|>a".into(), "![M a]f".into()),
        (
            format!(" to=self<|message|>a<|eom|>{LATER}  to=user<|message|>b"),
            "[R a]![M b]f".into(),
        ),
        (
            " to=self<|message|>a<|eom|><|start|>user<|message|>b".into(),
            "[R a]![M b]f".into(),
        ),
        // Control tokens as text.
        (
            " to=user<|message|>a<|patch|>b".into(),
            "[M a!<|patch|>b]f".into(),
        ),
        (
            " to=user<|message|>a<|message|>b".into(),
            "[M a!<|message|>b]f".into(),
        ),
        // No call to a declared tool, or not one alone.
        (" to=f<|message|>hm".into(), "![M hm]f".into()),
        (
            format!(" to=f<|message|>{}<|eom|>", call("a.g", "")),
            format!("![M {}]c", call("a.g", "")),
        ),
        (
            format!(" to=f<|message|>a{f}b"),
            "![M a]c[f {}][M b]f".into(),
        ),
        (
            format!(" to=f<|message|>{f}{f}"),
            "![f {}]".to_string() + &format!("[M {f}]f"),
        ),
    ];
    for (text, expected) in cases {
        let calls = expected.contains("[f ") || expected.contains("[a/g ");
        let reason = if calls {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        };
        let got = shown(&text, Some(&tools), StopCause::EndOfSequence);
        assert_eq!(got, (expected, reason), "{text}");
    }
}

/// A tool's message is text where there are no tools to call.
#[test]
fn without_tools_there_are_no_calls() {
    let f = call("f", "");
    let text = format!(" to=f<|message|>{f}");
    let none = json::parse("[]").unwrap();
    for tools in [None, Some(&none)] {
        let (given, reason) = shown(&text, tools, StopCause::EndOfSequence);
        assert_eq!((given, reason), (format!("![M {f}]f"), FinishReason::Stop));
    }
}

/// How an answer that did not end is given out.
#[test]
fn an_answer_cut_off_or_stopped() {
    use StopCause::{MaxTokens, StopSequence};
    let tools = tools();
    let half = "<atem:function_calls>\n<atem:invoke name=\"f\">\n";
    for (text, cause, expected) in [
        (String::new(), MaxTokens, "[U ]".to_string()),
        (" to=se".into(), MaxTokens, "[U  to=se]".into()),
        (
            " to=self<|message|>".into(),
            MaxTokens,
            "[U  to=self<|message|>]".into(),
        ),
        (" to=self<|message|>a".into(), MaxTokens, "[R a]".into()),
        (
            " to=self<|message|>a<|eom|>".into(),
            MaxTokens,
            "[R a][U ]".into(),
        ),
        (
            format!(" to=f<|message|>{half}"),
            MaxTokens,
            format!("[U  to=f<|message|>{half}]"),
        ),
        // With nothing to send back, no empty item.
        (
            " to=user<|message|>a<|eom|>".into(),
            MaxTokens,
            "[M a!]f".into(),
        ),
        (
            " to=user<|message|>a<|eom|><|start|>".into(),
            MaxTokens,
            "[M a!]f[U <|start|>]".into(),
        ),
        // A header the prompt's grammar does not read is held until the end.
        (
            " to=self<|message|>a<|eom|><|start|>us".into(),
            MaxTokens,
            "[R a]![U <|start|>us]".into(),
        ),
        // A stop sequence leaves nothing to continue.
        (" to=se".into(), StopSequence, String::new()),
        (" to=user<|message|>a".into(), StopSequence, "[M a]f".into()),
        (
            format!(" to=f<|message|>{half}"),
            StopSequence,
            format!("![M {half}]f"),
        ),
        (
            format!(" to=f<|message|>{}", call("f", "")),
            StopSequence,
            "![f {}]".into(),
        ),
    ] {
        assert_eq!(
            shown(&text, Some(&tools), cause).0,
            expected,
            "{text:?} {cause:?}"
        );
    }
}

/// The ids of reasoning are its messages', from the header to the end.
#[test]
fn reasoning_tokens_are_its_messages() {
    let tools = tools();
    let messages = [
        (" to=self<|message|>one two<|eom|>".to_string(), true),
        (
            format!("{LATER} to=commentary<|message|>three<|eom|>"),
            false,
        ),
        (
            format!("{LATER} to=f<|message|>{}<|eom|>", call("f", "")),
            false,
        ),
        (format!("{LATER} to=self<|message|>four<|eom|>"), true),
        (format!("{LATER} to=user<|message|>five"), false),
    ];
    let mut parser = parser(Some(&tools));
    let mut expected = 0;
    for (text, reasoning) in messages {
        let ids = written(&text, None);
        for (at, id) in ids.iter().enumerate() {
            parser.push_token(tokenizer(), *id).unwrap();
            let header = ids
                .iter()
                .position(|id| tokenizer().decode(&[*id], false).unwrap() == "<|message|>");
            let known = if reasoning && Some(at) >= header {
                at + 1
            } else {
                0
            };
            assert_eq!(
                parser.reasoning_tokens() as usize,
                expected + known,
                "{text} {at}"
            );
        }
        expected += if reasoning { ids.len() } else { 0 };
    }
    parser.finish(StopCause::EndOfSequence);
    assert_eq!(parser.reasoning_tokens() as usize, expected);
}

/// Bytes before a stop sequence that starts inside an id are text, whatever the id, and an
/// id past the vocabulary changes nothing.
#[test]
fn parts_of_ids_are_text() {
    let mut parser = parser(None);
    for id in written(" to=user<|message|>a", None) {
        parser.push_token(tokenizer(), id).unwrap();
    }
    assert!(
        parser
            .push_token(tokenizer(), tokenizer().vocab_size() as u32)
            .is_err()
    );
    assert!(!parser.is_severed());
    assert_eq!(parser.push_text_bytes(b"<|eo"), [Part::Text("<|eo".into())]);
    let finished = parser.finish(StopCause::StopSequence);
    assert_eq!(finished.parts, [Part::End(Some(Phase::FinalAnswer))]);
    assert!(!parser.resumes_exactly());
    assert!(parser.is_severed());
}

/// The ids of a resumed request's prompt are none of its answer's, wherever in the
/// reasoning the one before was cut.
#[test]
fn reasoning_tokens_are_the_answers_own() {
    let question = json!({"type": "message", "role": "user", "content": "q"});
    for last in [
        json!({"type": "unfinished", "content": " to=se"}),
        json!({"type": "unfinished", "content": " to=self<|message|>"}),
        json!({"type": "reasoning", "content": "Hm", "status": "incomplete"}),
    ] {
        let items: Vec<Item> = serde_json::from_value(json!([question, last])).unwrap();
        let prompt = muse::encode(&items, None, &EncodeOptions::default()).unwrap();
        let begun = Begun::after(tokenizer(), &prompt, &ids(&prompt));
        let calls = PrefixedCallIds("c".into());
        let mut parser = OutputParser::new(tokenizer(), begun, None, calls).unwrap();
        assert_eq!(parser.reasoning_tokens(), 0);
        let rest = if last["content"] == " to=se" {
            "lf<|message|>a<|eom|>"
        } else {
            "a<|eom|>"
        };
        let rest = written(rest, None);
        for id in &rest {
            parser.push_token(tokenizer(), *id).unwrap();
        }
        assert_eq!(parser.reasoning_tokens() as usize, rest.len(), "{last}");
    }
}
