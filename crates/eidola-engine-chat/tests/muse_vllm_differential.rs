//! Muse output parsing against vLLM's `muse_glimmer` parsers, as recorded by
//! `dev/muse_gen_vllm_fixtures.py`.
//!
//! On every output in the trained form the split into reasoning, what is said and calls,
//! and every call's arguments, are vLLM's, but for what is listed. Elsewhere the two part
//! where vLLM's drops text, or runs what this crate does not; each such case is listed
//! with the reason, and every case not listed agrees.

#[path = "support/muse.rs"]
mod support;

use eidola_common::items::Item;
use eidola_engine_chat::muse::{self, EncodeOptions};
use eidola_engine_chat::{StopCause, json};
use serde_json::Value;
use support::{read, tokenizer};

const DIFFERENCES: &[(&str, &str)] = &[
    (
        "trained/text that is a string",
        "a string argument is its text; vLLM decodes what is JSON, whatever its schema says",
    ),
    (
        "form/no recipient",
        "a message to nobody is said to the user; vLLM drops it beside another",
    ),
    (
        "form/no recipient later",
        "a message to nobody is said to the user; vLLM drops it beside another",
    ),
    (
        "form/no end before a header",
        "a header ends the message before it; vLLM leaves its start in the reasoning",
    ),
    (
        "form/bare header in reasoning",
        "the header is given out with the reasoning it is written in; vLLM holds it back",
    ),
    (
        "form/text before a call",
        "text around a call is said to the user; vLLM drops it",
    ),
    (
        "form/text after a call",
        "text around a call is said to the user; vLLM drops it",
    ),
    (
        "form/call left open",
        "a message that is no call is said to the user; vLLM drops it",
    ),
    (
        "form/extra attribute",
        "a tag is read as it is written in a prompt; vLLM skips what else it holds",
    ),
    (
        "form/a value with its own end",
        "a call that cannot be read whole is no call; vLLM runs it with the value cut short",
    ),
    (
        "form/undeclared argument",
        "an argument with no schema is its text; vLLM decodes what is JSON",
    ),
    (
        "form/an escaped name",
        "a name is read as it is quoted in a prompt; vLLM keeps the quoting",
    ),
    (
        "form/undeclared tool",
        "only a declared tool is called; vLLM passes the call on",
    ),
    (
        "form/tool named twice",
        "only a declared tool is called; vLLM takes the name's first half",
    ),
    (
        "form/recipient is another tool",
        "the message and the call name one tool; vLLM goes by the call",
    ),
    (
        "form/undeclared recipient of a declared call",
        "the message and the call name one tool; vLLM goes by the call",
    ),
    (
        "form/developer",
        "a message to nobody there is said to the user; vLLM drops it",
    ),
];

/// Reasoning, what is said, and calls, as vLLM's API gives them.
type Reading = (String, String, Vec<(String, Value)>);

fn ours(items: &[Item]) -> Reading {
    let mut reasoning = Vec::new();
    let mut said = String::new();
    let mut calls = Vec::new();
    for item in items {
        match item {
            Item::Reasoning { content, .. } => reasoning.push(content.clone()),
            Item::Message { content, .. } => said.extend(content.texts()),
            Item::FunctionCall {
                name, arguments, ..
            } => calls.push((name.clone(), serde_json::from_str(arguments).unwrap())),
            other => panic!("{other:?}"),
        }
    }
    (reasoning.join("\n"), said, calls)
}

#[test]
fn it_is_read_as_vllm_reads_it() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/muse/vllm_parser_cases.json"
    );
    let corpus: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tools = json::parse(&corpus["tools"].to_string()).unwrap();
    let question = serde_json::json!([{"type": "message", "role": "user", "content": "q"}]);
    let question: Vec<Item> = serde_json::from_value(question).unwrap();
    let prompt = muse::encode(&question, Some(&tools), &EncodeOptions::default()).unwrap();
    let mut listed: Vec<&str> = Vec::new();
    let mut problems = Vec::new();
    for case in corpus["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ids = tokenizer()
            .encode(case["output"].as_str().unwrap())
            .unwrap();
        let answer = read(&prompt, None, Some(&tools), &ids, StopCause::EndOfSequence);
        let text = |member: &str| case[member].as_str().unwrap().to_string();
        let calls = serde_json::from_value(case["calls"].clone()).unwrap();
        let theirs = (text("reasoning"), text("content"), calls);
        let ours = ours(&answer.items);
        let expected = DIFFERENCES.iter().find(|(listed, _)| *listed == name);
        listed.extend(expected.map(|(name, _)| *name));
        if (ours != theirs) != expected.is_some() {
            problems.push(format!("{name}: {ours:?}\n  vLLM: {theirs:?}"));
        }
        // And the trained form is what can be continued, with these, which are written back
        // as they were.
        let written_back = [
            "form/undeclared argument",
            "form/malformed value",
            "form/an escaped name",
        ];
        let comes_back = name.starts_with("trained/") || written_back.contains(&name);
        // An answer that ended with its call does not go on after it.
        let call = matches!(answer.items.last(), Some(Item::FunctionCall { .. }));
        let as_written = answer.severed == call.then_some(ids.len());
        if comes_back != as_written && (comes_back || answer.severed.is_none()) {
            problems.push(format!("{name}: severed {:?}", answer.severed));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert_eq!(listed.len(), DIFFERENCES.len(), "a listed case is gone");
}
