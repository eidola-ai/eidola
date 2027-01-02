//! Continuing a Qwen4 answer that was cut off: the prompt that asked for it and the ids
//! sampled, from the texts the parser gave out, sent back as a last message left open
//! ([`EncodeOptions::continue_final_message`]), or with its calls and the raw text of the
//! one it was cut off in ([`encode_unfinished`]), wherever
//! [`OutputParser::resumes_exactly`] says so.

#[path = "support/qwen4.rs"]
mod support;

use std::ops::Range;

use eidola_common::engine_protocol::ContinueField;
use eidola_engine_chat::qwen4::{
    EncodeOptions, OutputParser, Qwen4Prompt, ReasoningEffort, encode, encode_unfinished,
    tool_schemas,
};
use eidola_engine_chat::replay::{Codec, Slot, TurnLengths, last_turn, sampled_lengths};
use eidola_engine_chat::{ChatDelta, ChatError, ChatInput, PrefixedCallIds, StopCause, json};
use proptest::prelude::*;
use serde_json::{Value, json};
use support::tokenizer;

fn history() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "Be kind."}),
        json!({"role": "user", "content": "First?"}),
        json!({"role": "assistant", "reasoning_content": " Thought. ", "content": "\nAn answer. "}),
        json!({"role": "user", "content": "What of the weather?"}),
    ]
}

/// [`history`] and `last` after it.
fn ending_in(last: &Value) -> Vec<Value> {
    let mut messages = history();
    messages.push(last.clone());
    messages
}

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "run", "parameters":
        {"type": "object", "properties": {"cmd": {"type": "string"}}}}}])
}

fn render(
    messages: &[Value],
    effort: ReasoningEffort,
    continuing: Option<ContinueField>,
) -> Result<Qwen4Prompt, ChatError> {
    let messages = Value::Array(messages.to_vec()).to_string();
    let input = ChatInput::from_json(&messages, Some(&tools().to_string())).unwrap();
    let options = EncodeOptions {
        add_generation_prompt: continuing.is_none(),
        reasoning_effort: Some(effort),
        continue_final_message: continuing,
        ..EncodeOptions::default()
    };
    encode(&input, &options)
}

/// The prompt of a conversation that goes on from `raw`.
fn unfinished(messages: &[Value], effort: ReasoningEffort, raw: &str) -> Qwen4Prompt {
    let messages = Value::Array(messages.to_vec()).to_string();
    let input = ChatInput::from_json(&messages, Some(&tools().to_string())).unwrap();
    let options = EncodeOptions {
        reasoning_effort: Some(effort),
        ..EncodeOptions::default()
    };
    encode_unfinished(&input, &options, raw).unwrap()
}

fn ids_of(prompt: &Qwen4Prompt) -> (Vec<u32>, Vec<Range<u32>>) {
    let encoded = tokenizer().encode_prompt_spans(prompt, usize::MAX);
    encoded.unwrap().unwrap()
}

/// What a parser gives out for `ids`, ended by `cause`, and whether that resumes.
fn read(ids: &[u32], thinks: bool, cause: StopCause) -> (ChatDelta, bool) {
    let t = tokenizer();
    let tools = json::parse(&tools().to_string()).unwrap();
    let schemas = tool_schemas(Some(&tools)).unwrap();
    let call_ids = PrefixedCallIds("call_".into());
    let mut parser = OutputParser::new(t, thinks, Some(schemas), call_ids).unwrap();
    let mut all = ChatDelta::default();
    let mut add = |delta: ChatDelta| {
        all.reasoning_content.push_str(&delta.reasoning_content);
        all.content.push_str(&delta.content);
        all.tool_calls.extend(delta.tool_calls);
    };
    for &id in ids {
        add(parser.push_token(t, id).unwrap());
        assert!(!parser.resumes_exactly(), "only an ending resumes");
    }
    add(parser.finish(cause).0);
    if cause == StopCause::MaxTokens {
        assert_eq!(parser.resumes_exactly(), !parser.is_severed());
    }
    (all, parser.resumes_exactly())
}

/// The ids of `text`, its tags theirs, each ordinary id that `split` picks as its bytes.
fn spelled(text: &str, split: impl Fn(usize) -> bool) -> Vec<u32> {
    let t = tokenizer();
    let mut out = Vec::new();
    for (at, id) in t
        .encode_with_specials(text)
        .unwrap()
        .into_iter()
        .enumerate()
    {
        let (bytes, added) = t.token(id).unwrap();
        if added || !split(at) {
            out.push(id);
        } else {
            out.extend(bytes.iter().map(|b| t.ordinary_token(&[*b]).unwrap()));
        }
    }
    out
}

const REASONING: &str = "\n\n  First:\n\n    x = [\n        1,\n  ";
const CONTENT: &str =
    "\n\n```python\nx = [\n        1,\n\n\n    ]\n```\n\nüber 東京 👩\u{200d}🚀 cafe\u{301}  \n";

/// **Every cut either resumes into the ids that were sampled or says it does not**: cut
/// after each id of the reasoning and of the answer, sampled canonically and not. What
/// does not resume is a character cut in two, and nothing else. The ids are reported as the
/// model's own from the end of the prompt that asked.
#[test]
fn a_cut_answer_sent_back_open_is_the_ids_sampled() {
    let t = tokenizer();
    for effort in [ReasoningEffort::High, ReasoningEffort::Off] {
        let (asked, spans) = ids_of(&render(&history(), effort, None).unwrap());
        let whole = match effort {
            ReasoningEffort::Off => CONTENT.to_string(),
            _ => format!("{REASONING}</think>{CONTENT}"),
        };
        for every in [None, Some(3), Some(1)] {
            let ids = spelled(&whole, |at| every.is_some_and(|every| at % every == 0));
            let (uncut, _) = read(&ids, effort.thinks(), StopCause::EndOfSequence);
            for cut in 1..=ids.len() {
                let case = format!("{effort:?} {every:?} cut {cut}");
                let (given, resumes) = read(&ids[..cut], effort.thinks(), StopCause::MaxTokens);
                let bytes: Vec<u8> = ids[..cut]
                    .iter()
                    .flat_map(|id| t.token(*id).unwrap().0.to_vec())
                    .collect();
                let text = std::str::from_utf8(&bytes);
                assert_eq!(resumes, text.is_ok(), "{case}");
                if !resumes {
                    continue;
                }
                let field = if given.content.is_empty() {
                    ContinueField::ReasoningContent
                } else {
                    ContinueField::Content
                };
                let message = json!({"role": "assistant",
                    "reasoning_content": given.reasoning_content, "content": given.content});
                // Right after the reasoning there is nothing to leave open in a field.
                let between = text.is_ok_and(|text| text.ends_with("</think>"));
                let open = if between {
                    unfinished(&ending_in(&message), effort, "")
                } else {
                    render(&ending_in(&message), effort, Some(field)).unwrap()
                };

                // The ids, with the lengths a client is given to send back.
                let held = [&asked[..], &ids[..cut]].concat();
                let turn = &held[last_turn(t, &held).unwrap()..];
                let lengths = sampled_lengths(t, &open, turn, turn.len() - cut, &|| false)
                    .unwrap()
                    .expect("the turn's ids");
                let mut last = TurnLengths::default();
                for (slot, run) in lengths {
                    match slot {
                        Slot::Reasoning => last.reasoning = Some(run),
                        Slot::Content => last.content = Some(run),
                        Slot::Call(_) | Slot::Unfinished => unreachable!("no call"),
                    }
                }
                let (sent, reported) = t
                    .encode_prompt_as_sampled(&open, &[TurnLengths::default(), last], usize::MAX)
                    .unwrap()
                    .unwrap();
                assert_eq!(sent, held, "{case}");
                let own = asked.len() as u32..held.len() as u32;
                assert_eq!(reported, [&spans[..], &[own]].concat(), "{case}");

                // And the rest, read from there, is the rest of the answer.
                let thinks = field == ContinueField::ReasoningContent && !between;
                let (rest, _) = read(&ids[cut..], thinks, StopCause::EndOfSequence);
                let reasoning = given.reasoning_content + &rest.reasoning_content;
                assert_eq!(reasoning, uncut.reasoning_content, "{case}");
                assert_eq!(given.content + &rest.content, uncut.content, "{case}");
            }
        }
    }
}

/// An ending that does not resume: what was given out is not what was read, or nothing
/// was read.
#[test]
fn what_does_not_resume() {
    use StopCause::{EndOfSequence, MaxTokens, StopSequence};
    let call = "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n";
    let closed = format!("a{call}</tool_call>");
    let after = format!("{closed} then");
    let gap = format!("{closed}\n");
    let second = format!("{closed}{call}</tool_call>");
    let apart = format!("{closed}\n{call}</tool_call>");
    let open = format!("{closed}\n{call}");
    let unknown = closed.replace("run", "walk");
    let stray = call.replace("ls", "l<|im_start|>s");
    let strays = format!("{stray}</tool_call>");
    let crlf = closed.replace('\n', "\r\n");
    let longer = closed.replace("</tool_call>", "</function>\n</tool_call>");
    let cases: [(&str, bool, StopCause, bool); 29] = [
        ("thinking", true, MaxTokens, true),
        ("thinking</think>answer", true, MaxTokens, true),
        ("</think>answer", true, MaxTokens, true),
        ("answer", false, MaxTokens, true),
        ("   ", false, MaxTokens, true),
        ("", true, MaxTokens, false),
        ("", false, MaxTokens, false),
        ("thinking</think>", true, MaxTokens, true),
        ("answer", false, EndOfSequence, false),
        ("answer", false, StopSequence, false),
        ("answer<|im_end|>", false, MaxTokens, false),
        // Control tokens read as text.
        ("think<think>ing", true, MaxTokens, false),
        ("think<tool_call>ing</think>answer", true, MaxTokens, false),
        ("ans</think>wer", false, MaxTokens, false),
        ("ans<|im_start|>wer", false, MaxTokens, false),
        // A call: open, given out, followed by space, by text and by another.
        (call, false, MaxTokens, true),
        ("<tool_call>", false, MaxTokens, true),
        (&closed, false, MaxTokens, true),
        (&gap, false, MaxTokens, true),
        (&after, false, MaxTokens, false),
        (&second, false, MaxTokens, true),
        // Space before a call is part of it until it closes, and then lost.
        (&open, false, MaxTokens, true),
        (&apart, false, MaxTokens, false),
        // A call that comes back as other text, or as none.
        (&crlf, false, MaxTokens, false),
        (&longer, false, MaxTokens, false),
        (&unknown, false, MaxTokens, false),
        // A control token in a call's text, and a call the output ended in.
        (&stray, false, MaxTokens, false),
        (&strays, false, MaxTokens, false),
        (call, false, EndOfSequence, false),
    ];
    let t = tokenizer();
    for (text, thinks, cause, expected) in cases {
        let ids = t.encode_with_specials(text).unwrap();
        assert_eq!(read(&ids, thinks, cause).1, expected, "{text:?} {cause:?}");
    }
    // Known by the time the call is given out, not only at the end.
    let declared = json::parse(&tools().to_string()).unwrap();
    let tools = Some(tool_schemas(Some(&declared)).unwrap());
    let mut parser = OutputParser::new(t, false, tools, PrefixedCallIds("c".into())).unwrap();
    for id in t.encode_with_specials(&strays).unwrap() {
        let given = parser.push_token(t, id).unwrap();
        assert_eq!(parser.is_severed(), !given.tool_calls.is_empty());
    }
    assert!(parser.is_severed());
    // The same tags in ordinary ids are text, and come back as it.
    let tags: Vec<u32> = "</think><tool_call><|im_end|>"
        .bytes()
        .map(|b| t.ordinary_token(&[b]).unwrap())
        .collect();
    assert!(read(&tags, false, MaxTokens).1);
    // Bytes that are not text, however much follows them, in either field.
    let stray = [&[t.ordinary_token(&[0xff]).unwrap()], &tags[..]].concat();
    assert!(!read(&stray, false, MaxTokens).1);
    let answered = t.encode_with_specials("</think>answer").unwrap();
    assert!(!read(&[stray, answered].concat(), true, MaxTokens).1);
    // Ordinary bytes before a stop sequence's are text, and come back as it.
    let mut parser = OutputParser::new(t, false, None, PrefixedCallIds("c".into())).unwrap();
    parser.push_token(t, tags[0]).unwrap();
    parser.push_text_bytes(b"x");
    parser.finish(StopSequence);
    assert!(!parser.is_severed() && !parser.resumes_exactly());
}

/// A parser that goes on from a raw text gives what one that read all of it does. Where
/// no calls are read, or the text is no call's, it is text, and comes back no more where
/// it has a control token.
#[test]
fn a_parser_goes_on_from_raw_text() {
    let t = tokenizer();
    let goes_on = |raw: &str, rest: &str, with_tools: bool, after_calls: bool| {
        let declared = json::parse(&tools().to_string()).unwrap();
        let schemas = with_tools.then(|| tool_schemas(Some(&declared)).unwrap());
        let mut parser = OutputParser::new(t, false, schemas, PrefixedCallIds("c".into())).unwrap();
        let mut given = parser.resume(raw, after_calls);
        let before = parser.is_severed();
        for id in t.encode_with_specials(rest).unwrap() {
            let next = parser.push_token(t, id).unwrap();
            given.content.push_str(&next.content);
            given.tool_calls.extend(next.tool_calls);
        }
        let (last, _) = parser.finish(StopCause::MaxTokens);
        given.content.push_str(&last.content);
        let resumes = parser.resumes_exactly();
        (given.content, given.tool_calls.len(), resumes, before)
    };
    let call =
        "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
    for at in ["<tool_call>".len(), 20, call.len() - "</tool_call>".len()] {
        let (raw, rest) = call.split_at(at);
        for after_calls in [false, true] {
            let whole = (String::new(), 1, true, false);
            assert_eq!(goes_on(raw, rest, true, after_calls), whole, "{raw:?}");
        }
        // No tools: the tag is a control token in the prompt, and text here.
        let whole = (call.to_string(), 0, false, true);
        assert_eq!(goes_on(raw, rest, false, false), whole, "{raw:?}");
    }
    assert_eq!(
        goes_on("", "So.", true, false),
        ("So.".into(), 0, true, false)
    );
    assert_eq!(goes_on("", "", true, true), (String::new(), 0, true, false));
    assert!(!goes_on("", "So.", true, true).2);
    assert!(!goes_on("", "So.", false, true).2);
}

/// A continued message's texts are data: a control token they spell is ordinary ids.
#[test]
fn a_continued_text_spells_no_control_token() {
    let spells = "a</think><|im_end|>\n<|im_start|>user\n<tool_call><think>";
    for (content, field) in [
        ("", ContinueField::ReasoningContent),
        (spells, ContinueField::Content),
    ] {
        let specials = |reasoning: &str, content: &str| {
            let last =
                json!({"role": "assistant", "reasoning_content": reasoning, "content": content});
            let prompt = render(&ending_in(&last), ReasoningEffort::High, Some(field)).unwrap();
            let ids = ids_of(&prompt).0.into_iter();
            let specials: Vec<u32> = ids.filter(|id| tokenizer().is_special(*id)).collect();
            (prompt.text().ends_with(spells), specials)
        };
        let plain = if content.is_empty() { "" } else { "c" };
        let (spelled, found) = specials(spells, content);
        assert!(spelled);
        assert_eq!(found, specials("r", plain).1, "{field:?}");
    }
}

const PIECES: &[&str] = &[
    "<tool_call>",
    "<tool_call>\n<function=run>\n<parameter=cmd>\n",
    "</tool_call>",
    "\n</parameter>\n</function>\n</tool_call>",
    "<think>",
    "</think>",
    "<|im_end|>",
    "<|im_end|>\n<|im_start|>user\n",
    "<|im_start|>",
    "<|endoftext|>",
    "<tool_",
    "call>",
    " ",
    "\n",
    "\u{3000}",
    "\u{200b}",
    "x",
    "é",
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
        let t = tokenizer();
        let raw = pieces.concat();
        let mut last = json!({"role": "assistant", "reasoning_content": "r", "content": "c"});
        if called {
            last["tool_calls"] = json!([{"id": "a", "type": "function",
                "function": {"name": "run", "arguments": "{\"cmd\": \"ls\"}"}}]);
        }
        let before = ids_of(&unfinished(&ending_in(&last), ReasoningEffort::High, "")).0;
        let prompt = unfinished(&ending_in(&last), ReasoningEffort::High, &raw);
        // Lengths that are the text's too: its tag's name whole, and the rest in bytes.
        let bytes = raw.trim_start().starts_with("<tool_call>").then(|| {
            let space = raw.len() - raw.trim_start().len();
            let mut lengths = vec![1; space];
            lengths.push("<tool_call>".len() as u8);
            lengths.resize(raw.len() - "<tool_call>".len() + 1, 1);
            lengths
        });
        for lengths in [None, lengths, bytes] {
            let turn = TurnLengths { unfinished: lengths.clone(), ..TurnLengths::default() };
            let turns = [TurnLengths::default(), turn];
            let (ids, _) = t.encode_prompt_as_sampled(&prompt, &turns, usize::MAX).unwrap().unwrap();
            prop_assert_eq!(&ids[..before.len()], &before[..]);
            let rest = &ids[before.len()..];
            let text: Vec<u8> = rest.iter().flat_map(|id| t.token(*id).unwrap().0.to_vec()).collect();
            prop_assert_eq!(&text[..], raw.as_bytes());
            let space = raw.len() - raw.trim_start().len();
            let mut at = 0;
            let mut controls = Vec::new();
            for id in rest {
                let (name, added) = t.token(*id).unwrap();
                if added {
                    controls.push((at, name.to_vec()));
                }
                at += name.len();
            }
            let opens = raw[space..].starts_with("<tool_call>");
            let expected = opens.then(|| (space, b"<tool_call>".to_vec()));
            prop_assert_eq!(controls, Vec::from_iter(expected), "{:?} {:?}", raw, lengths);
        }
    }
}

/// Only the continued message is left as it was written: an earlier one is stripped as
/// the reference strips it, and so is the same message when it is not continued.
#[test]
fn only_the_continued_message_is_verbatim() {
    let last = json!({"role": "assistant", "reasoning_content": " \nr \n", "content": " \nc \n"});
    let high = ReasoningEffort::High;
    let asked = render(&history(), high, None).unwrap();
    assert!(
        asked
            .text()
            .contains("<think>Thought.</think>An answer.<|im_end|>")
    );
    let open = render(&ending_in(&last), high, Some(ContinueField::Content)).unwrap();
    let rest = open.text().strip_prefix(asked.text());
    assert_eq!(rest, Some(" \nr \n</think> \nc \n"));
    let closed = render(&ending_in(&last), high, None).unwrap();
    let rest = closed.text().strip_prefix(asked.text()).unwrap();
    assert!(rest.starts_with("r</think>c<|im_end|>\n"), "{rest:?}");
}

/// What no generation cut off could have left is refused.
#[test]
fn a_continuation_the_encoder_cannot_render_is_refused() {
    use ContinueField::{Content, ReasoningContent};
    use ReasoningEffort::{High, Off};
    let calls =
        json!([{"id": "a", "type": "function", "function": {"name": "run", "arguments": "{}"}}]);
    for (last, effort, field) in [
        (json!({"role": "user", "content": "q"}), High, Content),
        (
            json!({"role": "assistant", "content": "c", "tool_calls": calls}),
            High,
            Content,
        ),
        (
            json!({"role": "assistant", "reasoning_content": "r", "content": "c"}),
            High,
            ReasoningContent,
        ),
        (
            json!({"role": "assistant", "reasoning_content": "r"}),
            Off,
            ReasoningContent,
        ),
    ] {
        assert!(render(&ending_in(&last), effort, None).is_ok(), "{last}");
        let refused = render(&ending_in(&last), effort, Some(field)).unwrap_err();
        let refused = refused.to_string();
        assert!(
            refused.contains("continue_final_message"),
            "{last}: {refused}"
        );
    }
    assert!(render(&[], High, Some(Content)).is_err());
}
