//! Continuing a Muse answer that was cut off: wherever the cut, what the parser gave out,
//! sent back with its token lengths, is the prompt that asked and the ids sampled, or the
//! parser had said that it is not before it gave out what does not come back.

#[path = "support/muse.rs"]
mod support;

use eidola_common::items::Item;
use eidola_engine_chat::StopCause;
use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::muse::{self, Answered, EncodeOptions, MusePrompt};
use proptest::prelude::*;
use serde_json::{Value, json};
use support::{Answer, bytewise, ids, read, said, tokenizer, with_tokens, written};

fn tools() -> Json {
    let tools = r#"[
        {"type": "function", "function": {"name": "edit", "parameters": {"type": "object",
            "properties": {"new": {"type": "string"}, "lines": {"type": "array"}, "all": {"type": "boolean"}}}}},
        {"type": "function", "namespace": "sea", "function": {"name": "tide", "parameters": {"type": "object",
            "properties": {"at": {"type": "integer"}}}}}]"#;
    json::parse(tools).unwrap()
}

/// What the answers below are asked by.
fn question() -> Vec<Item> {
    serde_json::from_value(json!([
        {"type": "message", "role": "system", "content": "Be kind."},
        {"type": "message", "role": "user", "content": "First?"},
        {"type": "reasoning", "content": " Thought. "},
        {"type": "message", "role": "assistant", "content": "\nAn answer. "},
        {"type": "message", "role": "user", "content": "What of the sea?"},
    ]))
    .unwrap()
}

fn prompt(items: &[Item]) -> MusePrompt {
    muse::encode(items, Some(&tools()), &EncodeOptions::default()).unwrap()
}

const EDIT: &str = "<atem:function_calls>\n<atem:invoke name=\"edit\">\n\
    <atem:parameter name=\"new\">xs <| f\n  é 東京 <|eom|> </atem:parameter>\n\
    <atem:parameter name=\"lines\">[1, {\"a\": \"b\"}]</atem:parameter>\n\
    <atem:parameter name=\"all\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const TIDE: &str = "<atem:function_calls>\n<atem:invoke name=\"sea.tide\">\n\
    <atem:parameter name=\"at\">12</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const NONE: &str = "<atem:function_calls>\n<atem:invoke name=\"sea.tide\">\n</atem:invoke>\n</atem:function_calls>";
/// As the released model sometimes writes them.
const TWICE_NAMED: &str = "<atem:function_calls>\n<atem:invoke name=\"sea.tide.sea.tide\">\n</atem:invoke>\n</atem:function_calls>";
const TWICE_OPENED: &str = "<atem:function_calls>\n<atem:function_calls>\n<atem:invoke name=\"sea.tide\">\n</atem:invoke>\n</atem:function_calls>";

/// Answers in the trained form, each text spelling control tokens in places.
fn answers() -> Vec<Vec<(&'static str, &'static str)>> {
    vec![
        vec![
            (
                "self",
                "\n  First:\n\n    x = [\n      <|start|>assistant to=user ",
            ),
            ("commentary", "Looking 👩\u{200d}🚀 cafe\u{301}.\n"),
            ("edit", EDIT),
            ("self", "Then want to=sea.tide"),
            ("sea.tide", TIDE),
            ("sea.tide", NONE),
            ("user", " über 東京 <|message|>\n\n```python\nx = 1\n```\n"),
        ],
        vec![("user", "Hi")],
        vec![("sea.tide", TIDE)],
        vec![
            ("commentary", "A."),
            ("commentary", "B."),
            ("self", "C"),
            ("self", "D"),
            ("edit", EDIT),
        ],
    ]
}

/// The ids of an answer: control tokens where the format has them, and none that a text
/// spells. Its first message is opened by the prompt.
fn sampled_answer(messages: &[(&str, &str)], picks: Option<&[usize]>) -> Vec<u32> {
    let t = tokenizer();
    let mut out = Vec::new();
    for (at, (to, text)) in messages.iter().enumerate() {
        let opened = if at == 0 { "" } else { "<|start|>assistant" };
        out.extend(written(&format!("{opened} to={to}<|message|>"), None));
        // Never one of a control token's name.
        for part in text.split_inclusive("<|") {
            match picks {
                Some(picks) => out.extend(support::sampled(part, picks)),
                None => out.extend(t.encode(part).unwrap()),
            }
        }
        let last = at + 1 == messages.len() && *to != "commentary" && *to != "self";
        out.extend(written(if last { "<|eot|>" } else { "<|eom|>" }, None));
    }
    out
}

/// What is sent to continue `answer`, which `asked` gave after `ids` more: the same items
/// with their lengths, the last in the place of the one `asked` continued.
fn sent_back(asked: &[Item], held: &[u32], more: &[u32], answer: &Answer) -> Vec<Item> {
    let t = tokenizer();
    let mut turn = Answered::to(t, held);
    turn.sampled(more);
    let lengths = turn.lengths(t, &answer.items, &|| false).unwrap();
    let lengths = lengths.unwrap_or_else(|| panic!("no lengths for {answer:?}"));
    let continued = asked
        .last()
        .is_some_and(|last| last.status().is_some() || matches!(last, Item::Unfinished { .. }));
    let kept = asked.len() - usize::from(continued);
    let answered = answer.items.iter().zip(lengths);
    asked[..kept]
        .iter()
        .cloned()
        .chain(answered.map(|(item, lengths)| with_tokens(item, lengths)))
        .collect()
}

/// Where `ids` and `expected` first differ, and how each goes on.
fn difference(ids: &[u32], expected: &[u32]) -> Option<String> {
    let at = ids.iter().zip(expected).take_while(|(a, b)| a == b).count();
    let rest = |ids: &[u32]| tokenizer().decode(&ids[at..], false).unwrap();
    (ids != expected).then(|| {
        format!(
            "at {at}: {:?} {:?}, not {:?} {:?}",
            &ids[at..],
            rest(ids),
            &expected[at..],
            rest(expected)
        )
    })
}

/// Everything given out, the item that a request continued whole.
fn all(items: &[Item]) -> Vec<(Option<eidola_common::items::Phase>, String)> {
    items.iter().map(said).collect()
}

/// **Every cut of an answer in the trained form resumes into the ids that were sampled**,
/// but for one inside a character, which the text given out does not have. The rest of the
/// answer, read from there, is the rest of it.
#[test]
fn a_cut_answer_sent_back_is_the_ids_sampled() {
    let t = tokenizer();
    let asked = question();
    let first = prompt(&asked);
    let held = ids(&first);
    let tools = tools();
    let (mut cuts, mut inside) = (0, 0);
    for messages in answers() {
        for picks in [None, Some(&[0][..]), Some(&[1, 5, 0, 2][..])] {
            let sampled = sampled_answer(&messages, picks);
            let end = StopCause::EndOfSequence;
            let uncut = read(&first, None, Some(&tools), &sampled, end);
            // An answer that ended with its call does not go on after it.
            let call = matches!(uncut.items.last(), Some(Item::FunctionCall { .. }));
            let ended = |len: usize| call.then_some(len);
            assert_eq!(uncut.severed, ended(sampled.len()), "{messages:?}");
            let given: Vec<&str> = messages.iter().map(|(to, _)| *to).collect();
            assert_eq!(uncut.items.len(), given.len());
            for cut in 0..sampled.len() {
                let case = format!("{given:?} {picks:?} cut {cut}");
                cuts += 1;
                let answer = read(
                    &first,
                    None,
                    Some(&tools),
                    &sampled[..cut],
                    StopCause::MaxTokens,
                );
                let bytes: Vec<u8> = sampled[..cut]
                    .iter()
                    .flat_map(|id| t.token_bytes(*id).unwrap().to_vec())
                    .collect();
                assert_eq!(answer.severed, None, "{case}");
                assert_eq!(
                    answer.resumes,
                    std::str::from_utf8(&bytes).is_ok(),
                    "{case}"
                );
                if !answer.resumes {
                    inside += 1;
                    continue;
                }
                let sent = sent_back(&asked, &held, &sampled[..cut], &answer);
                let next = prompt(&sent);
                let now = [&held[..], &sampled[..cut]].concat();
                assert_eq!(difference(&ids(&next), &now), None, "{case} {sent:?}");

                let rest = read(&next, sent.last(), Some(&tools), &sampled[cut..], end);
                assert_eq!(joined(&answer, &rest), all(&uncut.items), "{case}");
                assert_eq!(rest.severed, ended(sampled.len() - cut), "{case}");

                // Cut again, a little further on.
                let more = &sampled[cut..sampled.len().min(cut + 3)];
                let again = read(&next, sent.last(), Some(&tools), more, StopCause::MaxTokens);
                if again.resumes {
                    let sent = sent_back(&sent, &now, more, &again);
                    let now = [&now[..], more].concat();
                    assert_eq!(difference(&ids(&prompt(&sent)), &now), None, "{case} again");
                }
            }
        }
    }
    assert!(
        cuts > 1500 && inside > 0 && inside * 10 < cuts,
        "{inside} of {cuts}"
    );
}

/// **Two slips of the released model are the calls they mean**: a tag that says the tool's
/// name twice, and a block opened twice, as it wrote them. The same in the encoder's tokens
/// and in single bytes; and cut anywhere before its end, each goes on into the ids it had
/// and comes to the same call. A prompt writes neither, so its end is reported.
#[test]
fn the_released_models_slips_are_calls() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/muse/released_slips.json"
    );
    let slips: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tools = json::parse(
        r#"[
        {"type": "function", "function": {"name": "plot", "parameters": {"type": "object",
            "properties": {"kind": {"type": "string"}, "x": {"type": "array"}, "y": {"type": "array"},
                "title": {"type": "string"}, "style": {"type": "object"}}}}},
        {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]"#,
    )
    .unwrap();
    let prompt =
        |items: &[Item]| muse::encode(items, Some(&tools), &EncodeOptions::default()).unwrap();
    let asked = question();
    let first = prompt(&asked);
    let held = ids(&first);
    let slips = slips.as_array().unwrap();
    assert_eq!(slips.len(), 2);
    for (slip, tool) in slips.iter().zip(["plot", "write_file"]) {
        let text = slip["output"].as_str().unwrap();
        let (header, body) = text.split_once("<|message|>").unwrap();
        let opening = written(
            &format!(" to=self<|message|>So.<|eom|>{header}<|message|>"),
            None,
        );
        let ends = written("<|eom|>", None);
        let whole = [opening.clone(), written(body, None), ends.clone()].concat();
        let bytes = [opening.clone(), bytewise(body.as_bytes()), ends].concat();
        let end = StopCause::EndOfSequence;
        let uncut = read(&first, None, Some(&tools), &whole, end);
        let [
            _,
            Item::FunctionCall {
                name, arguments, ..
            },
        ] = &uncut.items[..]
        else {
            panic!("{tool}: {:?}", uncut.items);
        };
        assert_eq!(name, tool);
        let given: Value = serde_json::from_str(arguments).unwrap();
        if tool == "plot" {
            assert_eq!(given["title"], "y < 10");
            assert_eq!(given["style"]["width"], 1.5);
            assert_eq!(given["y"].as_array().unwrap().len(), 9);
        } else {
            assert_eq!(given["path"], "/src/queue.ts");
            let (_, content) = body.split_once("name=\"content\">").unwrap();
            let (content, _) = content.split_once("</atem:parameter>").unwrap();
            assert_eq!(given["content"], content);
        }
        assert_eq!(uncut.severed, Some(whole.len()), "{tool}");
        let split = read(&first, None, Some(&tools), &bytes, end);
        assert_eq!(all(&split.items), all(&uncut.items), "{tool} in bytes");
        assert_eq!(split.severed, Some(bytes.len()), "{tool} in bytes");

        // Every cut in its header and its tags, and some in the long text between.
        let cuts = (opening.len() - 6..whole.len())
            .filter(|cut| *cut < 150 || cut + 40 > whole.len() || cut % 41 == 0);
        for cut in cuts {
            let (before, after) = whole.split_at(cut);
            let answer = read(&first, None, Some(&tools), before, StopCause::MaxTokens);
            assert!(answer.resumes, "{tool} cut {cut}");
            let sent = sent_back(&asked, &held, before, &answer);
            let next = prompt(&sent);
            let now = [&held[..], before].concat();
            assert_eq!(difference(&ids(&next), &now), None, "{tool} cut {cut}");
            let rest = read(&next, sent.last(), Some(&tools), after, end);
            assert_eq!(
                joined(&answer, &rest),
                all(&uncut.items),
                "{tool} cut {cut}"
            );
            assert_eq!(rest.severed, Some(after.len()), "{tool} cut {cut}");
        }
    }
}

/// A header in other ids than a prompt's does not come back: no item carries its lengths.
/// Until its message has one, the unfinished item does.
#[test]
fn a_header_sampled_in_other_ids_is_reported() {
    let asked = question();
    let first = prompt(&asked);
    let held = ids(&first);
    let tools = tools();
    let (to, later) = (" to=self", "assistant to=user");
    let as_encoded = |text: &str| tokenizer().encode(text).unwrap();
    let apart = |text: &str| support::sampled(text, &[0]);
    for (one, two, severed) in [
        (as_encoded(to), as_encoded(later), false),
        (apart(to), as_encoded(later), true),
        (as_encoded(to), apart(later), true),
    ] {
        let sampled = [
            one,
            written("<|message|>a<|eom|><|start|>", None),
            two,
            written("<|message|>b", None),
        ]
        .concat();
        let mut reported = false;
        for cut in 0..=sampled.len() {
            let answer = read(
                &first,
                None,
                Some(&tools),
                &sampled[..cut],
                StopCause::MaxTokens,
            );
            reported |= !answer.resumes;
            assert_eq!(answer.resumes, !reported, "once said, it stays so");
            if answer.resumes {
                let sent = sent_back(&asked, &held, &sampled[..cut], &answer);
                let now = [&held[..], &sampled[..cut]].concat();
                assert_eq!(difference(&ids(&prompt(&sent)), &now), None);
            } else if cut == sampled.len() {
                let mut turn = Answered::to(tokenizer(), &held);
                turn.sampled(&sampled);
                let lengths = turn.lengths(tokenizer(), &answer.items, &|| false);
                assert!(
                    lengths.unwrap().is_none(),
                    "none say how the header was sampled"
                );
            }
        }
        assert_eq!(reported, severed);
    }
}

/// What `answer`, cut off, and then `rest`, read from where it was, give out together.
fn joined(answer: &Answer, rest: &Answer) -> Vec<(Option<eidola_common::items::Phase>, String)> {
    let goes_on = |last: &Item| last.status().is_some() || matches!(last, Item::Unfinished { .. });
    let begun = usize::from(answer.items.last().is_some_and(goes_on));
    let before = &answer.items[..answer.items.len() - begun];
    [all(before), all(&rest.items)].concat()
}

/// What is unfinished and begins with letters is one token with the end of the prompt's
/// `assistant`, where nothing says how it was sampled. Its text is still its own.
#[test]
fn an_unfinished_text_in_one_token_with_the_role_is_its_own() {
    let asked = question();
    for text in ["e", "ante", "s to=self", "é"] {
        let raw: Item =
            serde_json::from_value(json!({"type": "unfinished", "content": text})).unwrap();
        let sent = [&asked[..], std::slice::from_ref(&raw)].concat();
        for (more, reads) in [("", text.to_string()), ("xy", format!("{text}xy"))] {
            let more = tokenizer().encode(more).unwrap();
            let again = read(
                &prompt(&sent),
                Some(&raw),
                None,
                &more,
                StopCause::MaxTokens,
            );
            let said = all(&again.items);
            assert_eq!(said, [(None, reads)], "{text:?}");
            assert!(again.resumes, "{text:?}");
        }
    }
}

/// A header the model writes inside its reasoning is read as one though the answer was cut
/// in it: its beginning is then the prompt's.
#[test]
fn a_header_in_a_text_is_read_across_a_cut() {
    let asked = question();
    let first = prompt(&asked);
    let held = ids(&first);
    let tools = tools();
    let sampled = written(
        &format!(" to=self<|message|>so to=sea.tide<|message|>{TIDE}"),
        None,
    );
    let end = StopCause::EndOfSequence;
    let whole = read(&first, None, Some(&tools), &sampled, end);
    assert!(matches!(
        whole.items[..],
        [Item::Reasoning { .. }, Item::FunctionCall { .. }]
    ));
    let severed = whole.severed.unwrap();
    for cut in 0..severed {
        let answer = read(
            &first,
            None,
            Some(&tools),
            &sampled[..cut],
            StopCause::MaxTokens,
        );
        let sent = sent_back(&asked, &held, &sampled[..cut], &answer);
        let rest = read(
            &prompt(&sent),
            sent.last(),
            Some(&tools),
            &sampled[cut..],
            end,
        );
        assert_eq!(joined(&answer, &rest), all(&whole.items), "cut {cut}");
        assert_eq!(rest.severed.map(|at| at + cut), Some(severed), "cut {cut}");
    }
}

/// Ids in and out of the trained form.
fn soup() -> impl Strategy<Value = Vec<u32>> {
    let part = prop::sample::select(
        &[
            "<|start|>",
            "<|start|>assistant to=",
            "<|message|>",
            "<|eom|>",
            "<|eom|>",
            "<|patch|>",
            " to=",
            " to=self<|message|>",
            "<|start|>assistant to=edit<|message|>",
            "<|start|>assistant to=user<|message|>",
            "<|start|>assistant to=sea.tide<|message|>",
            "<|start|>assistant to=commentary<|message|>",
            "<|start|>assistant to=no.tool<|message|>",
            "<|start|>user<|message|>",
            "self",
            "edit",
            "assistant",
            "text",
            " user",
            "us",
            " ",
            "\n",
            EDIT,
            TIDE,
            TIDE,
            NONE,
            TWICE_NAMED,
            TWICE_OPENED,
            "<atem:function_calls>\n",
            "</atem:invoke>",
            "é",
        ][..],
    );
    let raw = prop::sample::select(vec![0xff_u8, 0xe6, 0x9d, 0xb1, b'<', b'|']);
    prop_oneof![
        6 => part.prop_map(|text| written(text, None)),
        1 => raw.prop_map(|byte| bytewise(&[byte])),
        3 => readdressed(),
    ]
}

/// A message, in each state a message can be in, whose text or header names a recipient
/// before another `<|message|>`: from the text's start or after more of it, and with bytes
/// of broken characters in the name and right before and after it.
fn readdressed() -> impl Strategy<Value = Vec<u32>> {
    let opening = prop::sample::select(
        &[
            "",
            "<|start|>assistant",
            "<|start|>assistant to=edit<|message|>",
            "<|start|>assistant to=sea.tide<|message|>",
            "<|start|>assistant to=self<|message|>",
            "<|start|>assistant to=user<|message|>",
            "<|start|>assistant to=no.tool<|message|>",
        ][..],
    );
    let before = prop::sample::select(&["", "", " ", "é", "text ", TIDE][..]);
    let name =
        prop::sample::select(&["edit", "sea.tide", "self", "user", "commentary", "nobody"][..]);
    let broken = prop::collection::vec(
        (
            any::<prop::sample::Index>(),
            prop::sample::select(vec![0xff_u8, 0xe6, 0x9d]),
        ),
        0..3,
    );
    let after = prop::sample::select(&["", "", "", " ", "é"][..]);
    (opening, before, name, broken, after).prop_map(|(opening, before, name, broken, after)| {
        let mut named = format!("to={name}").into_bytes();
        for (at, byte) in broken {
            named.insert(at.index(named.len() + 1), byte);
        }
        [
            written(opening, None),
            written(before, None),
            bytewise(&named),
            written(after, None),
            written("<|message|>", None),
        ]
        .concat()
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// **Whatever is sampled, each cut resumes into it or had been said not to**, and it
    /// does before what the parser first said that after. Then again from the cut.
    #[test]
    fn every_cut_resumes_or_was_reported(
        parts in prop::collection::vec(soup(), 1..9),
        again in any::<prop::sample::Index>(),
    ) {
        let asked = question();
        let first = prompt(&asked);
        let held = ids(&first);
        let tools = tools();
        let sampled = parts.concat();
        let whole = read(&first, None, Some(&tools), &sampled, StopCause::EndOfSequence);
        for cut in 0..=sampled.len() {
            let answer = read(&first, None, Some(&tools), &sampled[..cut], StopCause::MaxTokens);
            prop_assert_eq!(answer.severed.is_some(), whole.severed.is_some_and(|at| at <= cut));
            if !answer.resumes {
                continue;
            }
            let sent = sent_back(&asked, &held, &sampled[..cut], &answer);
            let next = prompt(&sent);
            let now = [&held[..], &sampled[..cut]].concat();
            prop_assert_eq!(difference(&ids(&next), &now), None);

            let rest = read(&next, sent.last(), Some(&tools), &sampled[cut..], StopCause::EndOfSequence);
            prop_assert_eq!(joined(&answer, &rest), all(&whole.items));
            prop_assert_eq!(rest.severed.map(|at| at + cut), whole.severed);

            // Sent back as its texts alone, it is read as the same.
            let texts: Vec<Item> = sent.iter().map(|item| with_tokens(item, None)).collect();
            let rest = read(&prompt(&texts), texts.last(), Some(&tools), &sampled[cut..], StopCause::EndOfSequence);
            prop_assert_eq!(joined(&answer, &rest), all(&whole.items));

            // Cut again.
            let left = &sampled[cut..];
            let more = &left[..again.index(left.len() + 1)];
            let answer = read(&next, sent.last(), Some(&tools), more, StopCause::MaxTokens);
            let direct = read(&first, None, Some(&tools), &sampled[..cut + more.len()], StopCause::MaxTokens);
            prop_assert_eq!(answer.resumes, direct.resumes);
            if answer.resumes {
                let sent = sent_back(&sent, &now, more, &answer);
                let now = [&now[..], more].concat();
                prop_assert_eq!(difference(&ids(&prompt(&sent)), &now), None);
            }
        }
    }
}
