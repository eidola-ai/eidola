//! The Qwen4 response parsers: [`parse_response_ids`] against the
//! reference's `parse_assistant_response_ids` (`fixtures/qwen4/output_cases.json`),
//! the streaming [`OutputParser`] against it on outputs in the trained form,
//! and both, fuzzed, against the serving rule written out plainly; bytes
//! pushed as text (a stop sequence's cut) against the same bytes as ids.

#[path = "support/qwen4.rs"]
mod support;

use eidola_engine_chat::json::{self, Json};
use eidola_engine_chat::pysem::py_strip;
use eidola_engine_chat::qwen4::{OutputParser, parse_response_ids, tool_schemas};
use eidola_engine_chat::{
    ChatDelta, ChatError, FinishReason, PrefixedCallIds, StopCause, ToolSchemas,
};
use proptest::prelude::*;
use support::{corpus, ids, tokenizer};

const THINK_START: u32 = 248068;
const THINK_END: u32 = 248069;
const CALL_START: u32 = 248058;
const CALL_END: u32 = 248059;
const IM_END: u32 = 248046;

fn schemas(tools: &serde_json::Value) -> Option<ToolSchemas> {
    if tools.is_null() {
        return None;
    }
    Some(tool_schemas(Some(&json::parse(&tools.to_string()).unwrap())).unwrap())
}

/// Everything the streaming parser gives out for `ids`, fed one at a time.
fn stream(ids: &[u32], thinks: bool, tools: Option<ToolSchemas>) -> (ChatDelta, FinishReason) {
    let t = tokenizer();
    let mut parser = OutputParser::new(t, thinks, tools, PrefixedCallIds("call_".into())).unwrap();
    let mut all = ChatDelta::default();
    let mut add = |delta: ChatDelta| {
        all.reasoning_content.push_str(&delta.reasoning_content);
        all.content.push_str(&delta.content);
        all.tool_calls.extend(delta.tool_calls);
    };
    for &id in ids {
        add(parser.push_token(t, id).unwrap());
    }
    let (delta, reason) = parser.finish(StopCause::EndOfSequence);
    add(delta);
    (all, reason)
}

#[test]
fn reference_parser_matches() {
    let corpus = corpus("output_cases.json");
    let cases = corpus["cases"].as_array().unwrap();
    let t = tokenizer();
    let mut failures = Vec::new();
    let (mut parsed, mut refused) = (0, 0);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let got = parse_response_ids(t, &ids(&case["ids"]));
        match (case.get("error"), got) {
            (Some(_), Err(ChatError::InvalidInput(_))) => refused += 1,
            (None, Ok(got)) => {
                let calls: Vec<(String, String)> = got
                    .tool_calls
                    .iter()
                    .map(|(n, a)| (n.clone(), json::dumps_default(a)))
                    .collect();
                let expected: Vec<(String, String)> = case["tool_calls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| {
                        let n = c["name"].as_str().unwrap().to_string();
                        (n, c["arguments"].as_str().unwrap().to_string())
                    })
                    .collect();
                if got.reasoning_content.as_deref() != case["reasoning_content"].as_str()
                    || got.content.as_deref() != case["content"].as_str()
                    || calls != expected
                {
                    failures.push(format!("{name}: {got:?}"));
                }
                parsed += 1;
            }
            (expected, got) => {
                failures.push(format!("{name}: reference {expected:?}, rust {got:?}"))
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(
        parsed >= 300 && refused >= 100,
        "{parsed} parsed, {refused} refused"
    );
}

/// The ids after the generation prompt, which ends `<think>` (thinking) or
/// `<think></think>`.
fn generated(body: &[u32], thinks: bool) -> &[u32] {
    match body {
        [THINK_START, rest @ ..] if thinks => rest,
        [THINK_START, THINK_END, rest @ ..] => rest,
        _ => body,
    }
}

/// Whether every block in the output closes and only whitespace follows a
/// block: the trained form, where serving and the reference agree.
fn trained_form(body: &[u32]) -> bool {
    let body = match body.iter().position(|&id| id == IM_END) {
        Some(end) => &body[..end],
        None => body,
    };
    let Some(first) = body.iter().position(|&id| id == CALL_START) else {
        return true;
    };
    let mut in_block = true;
    let mut gap = Vec::new();
    for &id in &body[first + 1..] {
        match (in_block, id) {
            (true, CALL_END) => in_block = false,
            (true, _) => {}
            (false, CALL_START) => {
                in_block = true;
            }
            (false, _) => gap.push(id),
        }
    }
    !in_block && py_strip(&tokenizer().decode(&gap).unwrap()).is_empty()
}

#[test]
fn streaming_agrees_with_reference_on_trained_output() {
    let corpus = corpus("output_cases.json");
    let t = tokenizer();
    let mut compared = 0;
    for case in corpus["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let body = ids(&case["ids"]);
        let thinks = case["thinks"].as_bool().unwrap();
        let tools = schemas(&case["tools"]);
        let (got, _) = stream(generated(&body, thinks), thinks, tools.clone());
        let Ok(reference) = parse_response_ids(t, &body) else {
            continue;
        };
        let declared = reference
            .tool_calls
            .iter()
            .all(|(n, _)| tools.as_ref().is_some_and(|s| s.contains(n)));
        if !trained_form(&body) || !declared {
            continue;
        }
        compared += 1;
        assert_eq!(
            got.reasoning_content,
            reference.reasoning_content.clone().unwrap_or_default(),
            "{name}"
        );
        assert_eq!(
            got.content,
            reference.content.clone().unwrap_or_default(),
            "{name}"
        );
        assert_eq!(got.tool_calls.len(), reference.tool_calls.len(), "{name}");
        let tools = tools.unwrap_or_default();
        for (call, (ref_name, ref_args)) in got.tool_calls.iter().zip(&reference.tool_calls) {
            assert_eq!(&call.name, ref_name, "{name}");
            let ours = json::parse_strict(&call.arguments).unwrap();
            let (ours, theirs) = (ours.as_object().unwrap(), ref_args.as_object().unwrap());
            let keys = |o: &[(String, Json)]| o.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
            assert_eq!(keys(ours), keys(theirs), "{name}");
            for ((key, ours), (_, theirs)) in ours.iter().zip(theirs) {
                if tools.param_type(ref_name, key) == "string" {
                    // The text as written, which the reference reads with `json.loads`.
                    let Json::Str(text) = ours else {
                        panic!("{name}: {key} is not a string")
                    };
                    let read = json::parse_python_lenient(text)
                        .unwrap_or_else(|_| Json::Str(text.clone()));
                    // Compared as text: NaN is not equal to itself.
                    assert_eq!(
                        json::dumps_default(&read),
                        json::dumps_default(theirs),
                        "{name}: {key}"
                    );
                } else if theirs.is_finite() && !matches!(theirs, Json::Str(_)) {
                    assert_eq!(ours, theirs, "{name}: {key}");
                }
            }
        }
    }
    assert!(compared >= 150, "{compared} compared");
}

#[test]
fn serving_rule_examples() {
    let t = tokenizer();
    let text = |s: &str| t.encode_ordinary(s).unwrap();
    let tools = || {
        schemas(
            &serde_json::json!([{"name": "f", "parameters": {"properties": {"n": {"type": "integer"}}}}]),
        )
    };
    let call = |name: &str| {
        [
            vec![CALL_START],
            text(&format!(
                "\n<function={name}>\n<parameter=n>\n7\n</parameter>\n</function>\n"
            )),
            vec![CALL_END],
        ]
        .concat()
    };

    // Once the gap contains prose, even its spaces must stream immediately.
    for first in [call("f"), call("g")] {
        let mut p = OutputParser::new(t, false, tools(), PrefixedCallIds("call_".into())).unwrap();
        for id in first {
            p.push_token(t, id).unwrap();
        }
        for id in text("  ") {
            assert!(p.push_token(t, id).unwrap().is_empty());
        }
        let mut visible = String::new();
        for id in text("next ") {
            visible += &p.push_token(t, id).unwrap().content;
        }
        assert_eq!(visible, "  next ");
        assert!(p.finish(StopCause::EndOfSequence).0.is_empty());
    }

    // A call, then text after it: the text is content (the reference drops it).
    let ids = [text("hi"), call("f"), text(" and more"), vec![IM_END]].concat();
    let (got, reason) = stream(&ids, false, tools());
    assert_eq!(got.content, "hi and more");
    assert_eq!(got.tool_calls.len(), 1);
    assert_eq!(got.tool_calls[0].arguments, r#"{"n": 7}"#);
    assert_eq!(reason, FinishReason::ToolCalls);

    // An undeclared function's block is content, whole.
    let (got, reason) = stream(&[text("x"), call("g")].concat(), false, tools());
    assert_eq!(
        got.content,
        "x<tool_call>\n<function=g>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>"
    );
    assert_eq!(reason, FinishReason::Stop);

    // Cut off inside a block: content.
    let cut = &call("f")[..4];
    let (got, _) = stream(cut, false, tools());
    assert_eq!(
        got.content,
        format!("<tool_call>{}", t.decode(&cut[1..]).unwrap())
    );
    assert!(got.tool_calls.is_empty());

    // Without tools, `<tool_call>` is text.
    let (got, _) = stream(&call("f"), false, None);
    assert!(got.content.starts_with("<tool_call>\n<function=f>"));
    assert!(got.tool_calls.is_empty());

    // Reasoning ends only at the `</think>` id; spelled out, it is reasoning.
    let ids = [
        text("a </think> b"),
        vec![THINK_END],
        text("c"),
        vec![IM_END],
        text("ignored"),
    ]
    .concat();
    let (got, _) = stream(&ids, true, None);
    assert_eq!(
        (got.reasoning_content.as_str(), got.content.as_str()),
        ("a </think> b", "c")
    );

    // One character's bytes on either side of `</think>` are each U+FFFD.
    let c3 = t.encode_ordinary("é").unwrap();
    assert_eq!(c3.len(), 1);
    let bytes = t.token_bytes(c3[0]).unwrap().to_vec();
    let byte = |b: u8| {
        (0..t.vocab_size() as u32)
            .find(|&id| t.token_bytes(id) == Some(&[b]))
            .unwrap()
    };
    let (got, _) = stream(&[byte(bytes[0]), THINK_END, byte(bytes[1])], true, None);
    assert_eq!(
        (got.reasoning_content.as_str(), got.content.as_str()),
        ("\u{fffd}", "\u{fffd}")
    );

    // An id past the vocabulary is refused and changes nothing.
    let mut parser = OutputParser::new(t, true, None, PrefixedCallIds("c".into())).unwrap();
    assert_eq!(
        parser.push_token(t, 248_320),
        Err(ChatError::UnknownToken(248_320))
    );
}

/// The serving rule over a whole output, written out plainly.
fn serve_by_definition(
    ids: &[u32],
    thinks: bool,
    tools: Option<&ToolSchemas>,
) -> (String, String, Vec<(String, String)>) {
    let t = tokenizer();
    let ids = match ids.iter().position(|&id| id == IM_END) {
        Some(end) => &ids[..end],
        None => ids,
    };
    let decode = |ids: &[u32]| t.decode(ids).unwrap();
    let (reasoning, rest) = if thinks {
        match ids.iter().position(|&id| id == THINK_END) {
            Some(end) => (decode(&ids[..end]), &ids[end + 1..]),
            None => (decode(ids), &[][..]),
        }
    } else {
        (String::new(), ids)
    };
    let Some(schemas) = tools.filter(|s| !s.is_empty()) else {
        return (reasoning, decode(rest), Vec::new());
    };
    let first = rest
        .iter()
        .position(|&id| id == CALL_START)
        .unwrap_or(rest.len());
    let mut content = decode(&rest[..first]);
    let mut calls = Vec::new();
    let (mut at, mut gap, mut after_call) = (first, String::new(), false);
    while at < rest.len() {
        // `rest[at]` is `<tool_call>`.
        let Some(close) = rest[at + 1..]
            .iter()
            .position(|&id| id == CALL_END)
            .map(|p| at + 1 + p)
        else {
            if !(py_strip(&gap).is_empty() && after_call) {
                content.push_str(&gap);
            }
            content.push_str("<tool_call>");
            content.push_str(&decode(&rest[at + 1..]));
            return (reasoning, content, calls);
        };
        let body = decode(&rest[at + 1..close]);
        let call = eidola_engine_chat::qwen4::output::parse_call_markup(&body)
            .filter(|c| schemas.contains(c.name));
        let blank = py_strip(&gap).is_empty();
        if !(blank && (after_call || call.is_some())) {
            content.push_str(&gap);
        }
        match call {
            Some(call) => {
                let args = eidola_engine_chat::args::arguments_object(
                    call.parameters
                        .iter()
                        .map(|(k, v)| (k.to_string(), schemas.convert(call.name, k, v))),
                );
                calls.push((call.name.to_string(), json::dumps_default(&args)));
                after_call = true;
            }
            None => {
                content.push_str(&format!("<tool_call>{body}</tool_call>"));
                after_call = false;
            }
        }
        let next = rest[close + 1..]
            .iter()
            .position(|&id| id == CALL_START)
            .map_or(rest.len(), |p| close + 1 + p);
        gap = decode(&rest[close + 1..next]);
        at = next;
    }
    if !(py_strip(&gap).is_empty() && after_call) {
        content.push_str(&gap);
    }
    (reasoning, content, calls)
}

/// Output ids drawn to hit the parser's edges: control ids, markup pieces,
/// pieces of multi-byte characters, and any id at all.
fn output_ids() -> impl Strategy<Value = Vec<u32>> {
    let pieces = [
        "\n",
        "\r\n",
        "<function=f>",
        "<function=g>",
        "\n<parameter=n>\n",
        "<parameter=s>\n",
        "7",
        "x y",
        "\n</parameter>\n",
        "</function>\n",
        "</function>",
        " ",
        "é",
        "😀",
        "<tool_call>",
        "</think>",
    ];
    let piece = prop_oneof![
        3 => proptest::sample::select(vec![THINK_START, THINK_END, CALL_START, CALL_END, IM_END]).prop_map(|id| vec![id]),
        // A whole call, to a declared function or not.
        2 => proptest::sample::select(vec!["f", "g"]).prop_map(|name| {
            let body = format!("\n<function={name}>\n<parameter=n>\n7\n</parameter>\n<parameter=s>\n 8 \n</parameter>\n</function>\n");
            [vec![CALL_START], tokenizer().encode_ordinary(&body).unwrap(), vec![CALL_END]].concat()
        }),
        6 => proptest::sample::select(pieces.to_vec()).prop_map(|s| tokenizer().encode_ordinary(s).unwrap()),
        1 => (0u32..248_320).prop_map(|id| vec![id]),
        1 => proptest::sample::select(vec![0xC3u8, 0xA9, 0xF0, 0x9F, 0x98]).prop_map(|b| {
            let t = tokenizer();
            vec![(0..t.vocab_size() as u32).find(|&id| t.token_bytes(id) == Some(&[b])).unwrap()]
        }),
    ];
    proptest::collection::vec(piece, 0..40).prop_map(|pieces| pieces.concat())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 2000, ..ProptestConfig::default() })]

    #[test]
    fn streaming_is_the_serving_rule(ids in output_ids(), thinks: bool, with_tools: bool) {
        let tools = with_tools.then(|| schemas(&serde_json::json!([
            {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}}
        ])).unwrap());
        let (got, reason) = stream(&ids, thinks, tools.clone());
        let (reasoning, content, calls) = serve_by_definition(&ids, thinks, tools.as_ref());
        prop_assert_eq!(&got.reasoning_content, &reasoning);
        prop_assert_eq!(&got.content, &content);
        let got_calls: Vec<(String, String)> = got.tool_calls.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect();
        prop_assert_eq!(&got_calls, &calls);
        for (i, call) in got.tool_calls.iter().enumerate() {
            prop_assert_eq!(call.index, i);
            prop_assert!(json::parse_strict(&call.arguments).unwrap().as_object().is_some());
        }
        prop_assert_eq!(reason == FinishReason::ToolCalls, !calls.is_empty());
        // The reference never panics either; where it reads the output, the
        // reasoning is the same.
        if let Ok(reference) = parse_response_ids(tokenizer(), &[&[THINK_START][..], &ids].concat())
            && thinks
        {
            prop_assert_eq!(reference.reasoning_content.unwrap_or_default(), reasoning);
        }
    }
}

/// The id whose bytes are `b` alone.
fn byte_id(b: u8) -> u32 {
    static IDS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    IDS.get_or_init(|| {
        let t = tokenizer();
        (0..=255u8)
            .map(|b| {
                (0..t.vocab_size() as u32)
                    .find(|&id| t.token_bytes(id) == Some(&[b]))
                    .unwrap()
            })
            .collect()
    })[b as usize]
}

/// What the parser gives out for `ids`, then `bytes` (as text, or as their one-byte
/// ids), ended by a stop sequence.
fn cut(
    ids: &[u32],
    bytes: &[u8],
    as_text: bool,
    thinks: bool,
    tools: Option<ToolSchemas>,
) -> (ChatDelta, FinishReason) {
    let t = tokenizer();
    let mut parser = OutputParser::new(t, thinks, tools, PrefixedCallIds("call_".into())).unwrap();
    let mut all = ChatDelta::default();
    let mut add = |delta: ChatDelta| {
        all.reasoning_content.push_str(&delta.reasoning_content);
        all.content.push_str(&delta.content);
        all.tool_calls.extend(delta.tool_calls);
    };
    for &id in ids {
        add(parser.push_token(t, id).unwrap());
    }
    if as_text {
        add(parser.push_text_bytes(bytes));
    } else {
        for &b in bytes {
            add(parser.push_token(t, byte_id(b)).unwrap());
        }
    }
    let (delta, reason) = parser.finish(StopCause::StopSequence);
    add(delta);
    (all, reason)
}

/// A control token's leading bytes, pushed as text, are text where the parser is: the
/// reasoning, the answer, an open call's body (given out as content), or the gap after
/// a call; nothing once `<|im_end|>` has ended the output.
#[test]
fn bytes_pushed_as_text_are_text_where_the_parser_is() {
    let t = tokenizer();
    let text = |s: &str| t.encode_ordinary(s).unwrap();
    let tools = || {
        schemas(
            &serde_json::json!([{"name": "f", "parameters": {"properties": {"n": {"type": "integer"}}}}]),
        )
    };
    let call = [
        vec![CALL_START],
        text("\n<function=f>\n<parameter=n>\n7\n</parameter>\n</function>\n"),
        vec![CALL_END],
    ]
    .concat();

    let (got, reason) = cut(&text("abc"), b"</th", true, true, None);
    assert_eq!(
        (got.reasoning_content.as_str(), got.content.as_str()),
        ("abc</th", "")
    );
    assert_eq!(reason, FinishReason::Stop);

    let (got, _) = cut(
        &[text("r"), vec![THINK_END], text("a")].concat(),
        b"<tool_",
        true,
        true,
        tools(),
    );
    assert_eq!(
        (got.reasoning_content.as_str(), got.content.as_str()),
        ("r", "a<tool_")
    );

    let open = &call[..call.len() - 1];
    let (got, reason) = cut(open, b"</tool", true, false, tools());
    assert_eq!(
        got.content,
        "<tool_call>\n<function=f>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool"
    );
    assert!(got.tool_calls.is_empty());
    assert_eq!(reason, FinishReason::Stop);

    // After a call: whitespace beside it is dropped, prose is content, and the
    // finish says a call was made.
    let (got, reason) = cut(&call, b" \n", true, false, tools());
    assert_eq!((got.content.as_str(), got.tool_calls.len()), ("", 1));
    assert_eq!(reason, FinishReason::ToolCalls);
    let (got, _) = cut(&call, b" <t", true, false, tools());
    assert_eq!(got.content, " <t");

    // An unfinished character is U+FFFD, as at any span's end.
    let (got, _) = cut(&text("x"), &[0xC3], true, false, None);
    assert_eq!(got.content, "x\u{fffd}");

    let (got, _) = cut(&[text("x"), vec![IM_END]].concat(), b"<", true, false, None);
    assert_eq!(got.content, "x");
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1000, failure_persistence: None, ..ProptestConfig::default() })]

    /// Bytes pushed as text read exactly as the same bytes as ordinary one-byte ids,
    /// wherever the parser is.
    #[test]
    fn bytes_pushed_as_text_read_as_their_one_byte_ids(
        ids in output_ids(),
        bytes in proptest::collection::vec(any::<u8>(), 0..12),
        named in proptest::sample::select(vec!["</think>", "<tool_call>", "</tool_call>", "<|im_end|>", ""]),
        cut_at in 0usize..12,
        thinks: bool,
        with_tools: bool,
    ) {
        let tools = with_tools.then(|| schemas(&serde_json::json!([
            {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}}}}
        ])).unwrap());
        // Ordinary bytes, then the leading bytes of a control token's name.
        let mut bytes = bytes;
        bytes.extend_from_slice(&named.as_bytes()[..cut_at.min(named.len().saturating_sub(1))]);
        let as_text = cut(&ids, &bytes, true, thinks, tools.clone());
        let as_ids = cut(&ids, &bytes, false, thinks, tools);
        prop_assert_eq!(as_text, as_ids);
    }
}
