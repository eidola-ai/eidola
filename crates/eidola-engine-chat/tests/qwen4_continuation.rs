//! Continuing a Qwen4 answer that was cut off: the prompt that asked for it and the ids
//! sampled, from the texts the parser gave out, sent back as a last message left open
//! ([`EncodeOptions::continue_final_message`]), wherever
//! [`OutputParser::resumes_exactly`] says so.

#[path = "support/qwen4.rs"]
mod support;

use std::ops::Range;

use eidola_common::engine_protocol::ContinueField;
use eidola_engine_chat::qwen4::{
    EncodeOptions, OutputParser, Qwen4Prompt, ReasoningEffort, encode, tool_schemas,
};
use eidola_engine_chat::replay::{Codec, Slot, TurnLengths, last_turn, sampled_lengths};
use eidola_engine_chat::{ChatDelta, ChatError, ChatInput, PrefixedCallIds, StopCause, json};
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
/// does not resume is a character cut in two and a field not begun, and nothing else. The
/// ids are reported as the model's own from the end of the prompt that asked.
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
                let resumable = std::str::from_utf8(&bytes).is_ok_and(|s| !s.ends_with("</think>"));
                assert_eq!(resumes, resumable, "{case}");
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
                let open = render(&ending_in(&message), effort, Some(field)).unwrap();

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
                        Slot::Call(_) => unreachable!("no call"),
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
                let thinks = field == ContinueField::ReasoningContent;
                let (rest, _) = read(&ids[cut..], thinks, StopCause::EndOfSequence);
                let reasoning = given.reasoning_content + &rest.reasoning_content;
                assert_eq!(reasoning, uncut.reasoning_content, "{case}");
                assert_eq!(given.content + &rest.content, uncut.content, "{case}");
            }
        }
    }
}

/// An ending that does not resume: what was given out is not what was read, or there is
/// nothing open to go on in.
#[test]
fn what_does_not_resume() {
    use StopCause::{EndOfSequence, MaxTokens, StopSequence};
    let call = "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n";
    let closed = format!("a{call}</tool_call>");
    let after = format!("{closed} then");
    let cases: [(&str, bool, StopCause, bool); 17] = [
        ("thinking", true, MaxTokens, true),
        ("thinking</think>answer", true, MaxTokens, true),
        ("</think>answer", true, MaxTokens, true),
        ("answer", false, MaxTokens, true),
        ("   ", false, MaxTokens, true),
        ("", true, MaxTokens, false),
        ("thinking</think>", true, MaxTokens, false),
        ("answer", false, EndOfSequence, false),
        ("answer", false, StopSequence, false),
        ("answer<|im_end|>", false, MaxTokens, false),
        // Control tokens read as text.
        ("think<think>ing", true, MaxTokens, false),
        ("think<tool_call>ing</think>answer", true, MaxTokens, false),
        ("ans</think>wer", false, MaxTokens, false),
        ("ans<|im_start|>wer", false, MaxTokens, false),
        // A call: open, given out, and followed by text.
        (call, false, MaxTokens, false),
        (&closed, false, MaxTokens, false),
        (&after, false, MaxTokens, false),
    ];
    let t = tokenizer();
    for (text, thinks, cause, expected) in cases {
        let ids = t.encode_with_specials(text).unwrap();
        assert_eq!(read(&ids, thinks, cause).1, expected, "{text:?} {cause:?}");
    }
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
