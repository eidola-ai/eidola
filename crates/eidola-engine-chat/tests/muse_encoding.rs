//! Muse's prompt against the released template's (`dev/muse_gen_fixtures.py`), and what
//! a later prompt shares with an earlier one.

#[path = "support/muse.rs"]
mod support;

use eidola_common::items::{Content, Item, Phase, Role, TokenLengths};
use eidola_engine_chat::json;
use eidola_engine_chat::muse::{self, EncodeOptions, MESSAGE, START};
use proptest::prelude::*;
use serde_json::{Value, json};
use support::{corpus, ids, tokenizer};

fn items(items: Value) -> Vec<Item> {
    serde_json::from_value(items).unwrap()
}

fn text(items: &[Item]) -> String {
    let prompt = muse::encode(items, None, &EncodeOptions::default()).unwrap();
    prompt.prompt.into_text()
}

/// The assistant says `item`.
fn is_assistants(item: &Item) -> bool {
    match item {
        Item::Message { role, .. } => *role == Role::Assistant,
        Item::FunctionCallOutput { .. } => false,
        _ => true,
    }
}

#[test]
fn every_prompt_is_the_references() {
    let corpus = corpus();
    assert!(corpus.len() > 200, "{} cases", corpus.len());
    for case in &corpus {
        let prompt = case.encode(&case.items);
        assert_eq!(prompt.prompt.text(), case.prompt, "{}", case.name);
        assert_eq!(ids(&prompt), case.ids, "{}", case.name);
    }
}

/// The prompts that are not the released template's, each because of a text the template
/// rewrites, and nowhere but in it.
#[test]
fn only_a_text_the_template_rewrites_is_different() {
    let rewritten = |prompt: &str| {
        // Every `<|` is broken up in both prompts, the template's own included, since
        // the text alone does not tell them apart.
        prompt
            .replace("<image>", "< image>")
            .replace("<video>", "< video>")
            .replace("easoning effort", "easoning strength")
            .replace("easoning Effort", "easoning Strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
            .replace("&lt;image&gt;", "&lt; image&gt;")
            .replace("&lt;video&gt;", "&lt; video&gt;")
            .replace("<|", "< |")
            .replace("&lt;|", "&lt; |")
    };
    let mut different = 0;
    for case in corpus() {
        let Some(template) = &case.template else {
            continue;
        };
        different += 1;
        let (ours, theirs) = (rewritten(&case.prompt), template.replace("<|", "< |"));
        // A spelling of "reasoning effort" keeps the effort's line, which the template
        // leaves out for it.
        let line = "Reasoning strength: 8.\n\n";
        assert!(
            ours == theirs || ours.replacen(line, "", 1) == theirs,
            "{}: {ours}\n{theirs}",
            case.name
        );
        assert_ne!(case.prompt, *template);
    }
    assert!(different > 50, "{different} cases");
}

/// A turn's prompt is the start of every later one: nothing an answer, its calls'
/// outputs or a new message add changes an id before them.
#[test]
fn the_next_prompt_goes_on_from_this_one() {
    let mut turns = 0;
    for case in corpus() {
        let whole = ids(&case.encode(&case.items));
        for at in 1..case.items.len() {
            // Where an answer was asked for.
            if is_assistants(&case.items[at - 1]) || !is_assistants(&case.items[at]) {
                continue;
            }
            turns += 1;
            let asked = ids(&case.encode(&case.items[..at]));
            assert!(whole.starts_with(&asked), "{}: item {at}", case.name);
        }
    }
    assert!(turns > 150, "{turns} turns");
}

/// An output is named after the call before it, whatever a later call is named.
#[test]
fn a_later_call_renames_no_output() {
    let call = |name: &str| json!({"type": "function_call", "call_id": "c", "name": name, "arguments": "{}"});
    let output = json!({"type": "function_call_output", "call_id": "c", "output": "x"});
    let first = text(&items(json!([call("f"), output])));
    let both = text(&items(json!([call("f"), output, call("g"), output])));
    assert!(first.contains("<|start|>tool f<|message|><tool_output name=\"f\">"));
    let asked = first.strip_suffix("<|start|>assistant").unwrap();
    let rest = both.strip_prefix(asked).unwrap();
    assert!(rest.contains("<|start|>tool g<|message|><tool_output name=\"g\">"));
}

/// However many items in a row are left out, the prompt is the one without them, and the
/// work follows their number: looking ahead from each would not end here.
#[test]
fn a_long_run_of_omitted_items_costs_its_length() {
    let mut given = items(json!([
        {"type": "message", "role": "user", "content": "q"},
        {"type": "message", "role": "assistant", "content": "Looking."},
        {"type": "reasoning", "content": ""},
        {"type": "message", "role": "assistant", "content": ""},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
        {"type": "reasoning", "content": ""},
        {"type": "function_call_output", "call_id": "c", "output": "x"},
    ]));
    let omitted = given[2..4].to_vec();
    given.splice(2..4, omitted.into_iter().cycle().take(400_000));
    let after = given.len() - 2;
    given.splice(after..after + 1, vec![given[after].clone(); 200_000]);
    assert!(given.len() > 600_000);
    let plain: Vec<Item> = given
        .iter()
        .filter(|item| match item {
            Item::Reasoning { .. } => false,
            Item::Message { content, .. } => content.texts().any(|text| !text.is_empty()),
            _ => true,
        })
        .cloned()
        .collect();
    assert_eq!(plain.len(), 4);
    assert_eq!(text(&given), text(&plain));
}

/// An item that is to be continued is left open, one with no text yet included.
#[test]
fn a_cut_item_is_left_open() {
    for (item, header) in [
        (json!({"type": "reasoning"}), "self"),
        (json!({"type": "message", "role": "assistant"}), "user"),
        (
            json!({"type": "message", "role": "assistant", "phase": "final_answer"}),
            "user",
        ),
        (
            json!({"type": "message", "role": "assistant", "phase": "commentary"}),
            "commentary",
        ),
    ] {
        for begun in ["", "Su", "Sunny \n"] {
            let mut item = item.clone();
            item["content"] = begun.into();
            let asked = json!({"type": "message", "role": "user", "content": "q"});
            let asked = items(json!([asked]));
            item["status"] = "incomplete".into();
            let cut: Vec<Item> = [asked.clone(), items(json!([item]))].concat();
            let expected = format!("{} to={header}<|message|>{begun}", text(&asked));
            assert_eq!(text(&cut), expected);
        }
    }
}

#[test]
fn what_it_does_not_render_is_refused() {
    let refused = |given: Value, tools: Option<&str>| {
        let tools = tools.map(|tools| json::parse(tools).unwrap());
        muse::encode(&items(given), tools.as_ref(), &EncodeOptions::default())
            .unwrap_err()
            .to_string()
    };
    for arguments in ["[]", "1", "\"x\"", "{\"a\":", "null"] {
        let call =
            json!({"type": "function_call", "call_id": "c", "name": "f", "arguments": arguments});
        assert!(refused(json!([call]), None).contains("input[0].arguments"));
    }
    let unfinished = json!([{"type": "unfinished", "content": " to=se"}]);
    assert!(refused(unfinished, None).contains("input[0]"));
    for (tools, at) in [
        (r#"{}"#, "tools"),
        (r#"[{"type": "function"}]"#, "tools[0].function"),
        (r#"[{"function": {"name": 1}}]"#, "tools[0].name"),
        (
            r#"[{"function": {"name": "f", "description": 1}}]"#,
            "tools[0].description",
        ),
        (
            r#"[{"function": {"name": "f"}, "namespace": {}}]"#,
            "tools[0].namespace",
        ),
        (
            r#"[{"function": {"name": "f"}, "namespace": {"name": "n", "description": 1}}]"#,
            "tools[0].namespace",
        ),
    ] {
        assert!(refused(json!([]), Some(tools)).contains(at), "{tools}");
    }
}

/// The ids of `text` as ordinary tokens, split where `picks` says: each token is the
/// longest or the shortest there is, or one between.
fn sampled(text: &str, picks: &[usize]) -> Vec<u32> {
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

fn lengths(ids: &[u32]) -> Option<TokenLengths> {
    TokenLengths::from_lengths(
        ids.iter()
            .map(|id| tokenizer().token_bytes(*id).unwrap().len()),
    )
}

fn with_tokens(item: &Item, given: Option<TokenLengths>) -> Item {
    let mut item = item.clone();
    match &mut item {
        Item::Message { tokens, .. }
        | Item::Reasoning { tokens, .. }
        | Item::FunctionCall { tokens, .. } => *tokens = given,
        _ => {}
    }
    item
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// An answer sent back with its token lengths is the ids it was sampled in, and the
    /// prompt is the same text with them as without, also where they are not its own.
    #[test]
    fn an_answer_is_encoded_as_it_was_sampled(
        reasoning in "[a-zA-Z <|é\n.]{1,24}",
        said in "[a-zA-Z <|é\n.]{1,24}",
        value in "[a-zA-Z <|é\n.]{0,24}",
        picks in prop::collection::vec(any::<usize>(), 1..6),
    ) {
        let question = Item::Message {
            role: Role::User, content: Content::Text("q".into()), phase: None, status: None, tokens: None,
        };
        let answer = [
            Item::Reasoning { content: reasoning, status: None, tokens: None },
            Item::Message {
                role: Role::Assistant, content: Content::Text(said), phase: Some(Phase::Commentary),
                status: None, tokens: None,
            },
            Item::FunctionCall {
                call_id: "c".into(), name: "f".into(), arguments: json!({"a": value}).to_string(),
                namespace: None, tokens: None,
            },
        ];
        let encode = |answer: Vec<Item>| {
            let all: Vec<Item> = std::iter::once(question.clone()).chain(answer).collect();
            muse::encode(&all, None, &EncodeOptions::default()).unwrap()
        };
        let plain = encode(answer.to_vec());
        // The text of each of the answer's messages, between its header and its end.
        let whole = plain.prompt.text().to_string();
        let turn = whole.rfind("<|start|>user<|message|>q").unwrap();
        let bodies: Vec<&str> = whole[turn..]
            .split(START)
            .filter_map(|message| message.strip_prefix("assistant to="))
            .map(|message| {
                let text = message.split_once(MESSAGE).unwrap().1;
                &text[..text.rfind("<|eo").unwrap()]
            })
            .collect();
        prop_assert_eq!(bodies.len(), 3);

        let runs: Vec<Vec<u32>> = bodies.iter().map(|body| sampled(body, &picks)).collect();
        let given = answer.iter().zip(&runs).map(|(item, run)| with_tokens(item, lengths(run)));
        let prompt = encode(given.collect());
        prop_assert_eq!(&prompt.prompt, &plain.prompt);
        let got = ids(&prompt);
        prop_assert_eq!(tokenizer().decode(&got, false).unwrap(), whole);
        let message = tokenizer().token_to_id(MESSAGE).unwrap();
        let mut left = got.as_slice();
        for run in &runs {
            // Each run after one of the headers, in order.
            let at = (0..left.len())
                .find(|&at| left[at] == message && left[at + 1..].starts_with(run));
            prop_assert!(at.is_some(), "a run was not encoded as it was sampled");
            left = &left[at.unwrap() + 1 + run.len()..];
        }

        // One byte more than there is.
        let wrong = answer.iter().zip(&runs).map(|(item, run)| {
            let sizes = run.iter().map(|id| tokenizer().token_bytes(*id).unwrap().len());
            with_tokens(item, TokenLengths::from_lengths(sizes.chain([1])))
        });
        prop_assert_eq!(ids(&encode(wrong.collect())), ids(&plain));
    }
}
