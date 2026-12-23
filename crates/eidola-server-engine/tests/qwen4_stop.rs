//! Stop sequences on Qwen4, whose output is parsed from ids: matched over the ids'
//! bytes, as the text formats match their decoded text (`pipeline`, Stop sequences).
//!
//! - Fuzzed: the decoder with stop sequences, fed in any chunks, gives out exactly
//!   what it gives out without them for the output cut at the first match, the cut
//!   id's bytes before the match read as one-byte ids, and counts the tokens through
//!   the one that completed the match.
//! - The same stops on the same output read alike on Qwen4 and on Qwen3.8 (a text
//!   format with the same tags): inside reasoning, the answer and a call's markup, a
//!   stop that is a tag's text or cuts one, and after a call.
//! - End to end: a stop ends the stream and cancels the request in the engine.

mod common;

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use common::*;
use eidola_engine::engine::FinishReason as EngineFinish;
use eidola_engine_chat::qwen4::{self, Qwen4Tokenizer};
use eidola_engine_chat::{OutputConfig, ToolSchemas};
use eidola_server_engine::model::{LoadedModel, Served};
use eidola_server_engine::pipeline::{Decoder, Decoding};
use proptest::prelude::*;
use serde_json::{Value, json};

fn tokenizer() -> Arc<Qwen4Tokenizer> {
    match qwen4_loaded().served() {
        Served::Qwen4 { tokenizer, .. } => tokenizer.clone(),
        _ => panic!("the Qwen4 dev model"),
    }
}

fn special(name: &str) -> u32 {
    tokenizer().special_id(name).unwrap()
}

/// The id whose bytes are `b` alone.
fn byte_id(b: u8) -> u32 {
    static IDS: OnceLock<Vec<u32>> = OnceLock::new();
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

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "lookup", "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
    }}}])
}

/// Everything a decoder gave out, and how it ended.
#[derive(Debug, Default, PartialEq)]
struct Out {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    finish: Option<&'static str>,
    continuable: Option<bool>,
    completion_tokens: u32,
    stopped: bool,
}

/// Feeds `tokens` in pushes of the sizes `chunks` cycles through, the last carrying
/// `finish`.
fn decode(
    model: Arc<LoadedModel>,
    output: Decoding,
    stop: &[&str],
    tokens: &[u32],
    chunks: &[usize],
    finish: EngineFinish,
) -> Out {
    let mut decoder = Decoder::new(
        model,
        output,
        stop.iter().map(|s| s.to_string()).collect(),
        "call_".into(),
    );
    let mut out = Out::default();
    let mut at = 0;
    let mut sizes = chunks.iter().cycle();
    loop {
        let n = (*sizes.next().unwrap()).max(1).min(tokens.len() - at);
        let last = at + n == tokens.len();
        let step = decoder
            .push(&tokens[at..at + n], last.then_some(finish))
            .unwrap();
        at += n;
        out.reasoning.push_str(&step.delta.reasoning_content);
        out.content.push_str(&step.delta.content);
        out.calls.extend(
            step.delta
                .tool_calls
                .into_iter()
                .map(|c| (c.name, c.arguments)),
        );
        if let Some(f) = step.finish {
            assert!(out.finish.is_none(), "one finish");
            out.finish = Some(f.as_str());
            out.continuable = step.continuable;
        }
        out.stopped |= step.stopped_by_sequence;
        if last {
            break;
        }
    }
    out.completion_tokens = decoder.completion_tokens();
    out
}

fn qwen4_output(thinks: bool, with_tools: bool) -> Decoding {
    let declared = eidola_engine_chat::json::parse(&tools().to_string()).unwrap();
    Decoding::Qwen4 {
        thinks,
        tools: with_tools.then(|| qwen4::tool_schemas(Some(&declared)).unwrap()),
    }
}

/// The earliest-ending occurrence of any of `stops` in `stream` (ties to the longest):
/// its start and end.
fn first_match(stops: &[String], stream: &[u8]) -> Option<(usize, usize)> {
    stops
        .iter()
        .filter_map(|s| {
            let s = s.as_bytes();
            stream
                .windows(s.len())
                .position(|w| w == s)
                .map(|at| (at + s.len(), at))
        })
        .min()
        .map(|(end, start)| (start, end))
}

/// Output ids drawn to meet the parser's edges and the matcher's: control ids, whole
/// calls, markup pieces, multi-byte characters and their lone bytes, and any id but an
/// end-of-sequence one (the engine ends a response at those).
fn output_ids() -> impl Strategy<Value = Vec<u32>> {
    let pieces = [
        "\n",
        "<function=lookup>",
        "\n<parameter=query>\n",
        "x y",
        "\n</parameter>\n",
        "</function>\n",
        "</think>",
        "<tool_call>",
        "é",
        "😀",
        " think> ",
    ];
    let controls = vec![
        special("</think>"),
        special("<tool_call>"),
        special("</tool_call>"),
    ];
    let piece = prop_oneof![
        3 => proptest::sample::select(controls).prop_map(|id| vec![id]),
        2 => proptest::sample::select(vec!["lookup", "other"]).prop_map(|name| {
            let body = format!("\n<function={name}>\n<parameter=query>\nv\n</parameter>\n</function>\n");
            [
                vec![special("<tool_call>")],
                tokenizer().encode_ordinary(&body).unwrap(),
                vec![special("</tool_call>")],
            ]
            .concat()
        }),
        6 => proptest::sample::select(pieces.to_vec())
            .prop_map(|s| tokenizer().encode_ordinary(s).unwrap()),
        1 => (0u32..248_320)
            .prop_filter("not an end of sequence", |&id| {
                !qwen4_loaded().eos_token_ids().contains(&id) && id != special("<|im_end|>")
            })
            .prop_map(|id| vec![id]),
        1 => proptest::sample::select(vec![0xC3u8, 0xA9, 0xF0, 0x9F]).prop_map(|b| vec![byte_id(b)]),
    ];
    proptest::collection::vec(piece, 0..24).prop_map(|pieces| pieces.concat())
}

/// Stop sequences: pieces of the output's own bytes (whole characters), its end
/// followed by a character it lacks (held back to the end, never matched), tags and
/// their parts, and sequences repeated.
fn stops_for(stream: &[u8], picks: &[(usize, usize, usize)]) -> Vec<String> {
    let named = [
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "think>",
        "<tool",
        "\n",
        "é",
        "<|im_end|>",
    ];
    picks
        .iter()
        .map(|&(kind, a, b)| {
            if kind % 3 == 0 || stream.is_empty() {
                return named[a % named.len()].to_string();
            }
            let (start, end) = if kind % 3 == 1 {
                (stream.len().saturating_sub(1 + b % 12), stream.len())
            } else {
                let start = a % stream.len();
                (start, (start + 1 + b % 12).min(stream.len()))
            };
            match std::str::from_utf8(&stream[start..end]) {
                Ok(s) if kind % 3 == 1 => format!("{s}\u{1}"),
                Ok(s) => s.to_string(),
                Err(_) => named[b % named.len()].to_string(),
            }
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn a_stop_cuts_the_output_where_its_bytes_match(
        ids in output_ids(),
        picks in proptest::collection::vec((0usize..6, any::<usize>(), any::<usize>()), 1..=4),
        chunks in proptest::collection::vec(1usize..5, 1..4),
        thinks: bool,
        with_tools: bool,
        ends_with_eos: bool,
    ) {
        let model = qwen4_loaded();
        let t = tokenizer();
        let stream: Vec<u8> = ids.iter().flat_map(|&id| t.token_bytes(id).unwrap().to_vec()).collect();
        let stops = stops_for(&stream, &picks);
        let refs: Vec<&str> = stops.iter().map(String::as_str).collect();
        let (tokens, finish) = if ends_with_eos {
            ([&ids[..], &[special("<|im_end|>")]].concat(), EngineFinish::Stop)
        } else {
            (ids.clone(), EngineFinish::Length)
        };
        if tokens.is_empty() {
            return Ok(());
        }
        let got = decode(model.clone(), qwen4_output(thinks, with_tools), &refs, &tokens, &chunks, finish);
        let expected = match first_match(&stops, &stream) {
            None => decode(model.clone(), qwen4_output(thinks, with_tools), &[], &tokens, &chunks, finish),
            Some((start, end)) => {
                // The ids before the match, then the cut id's bytes before it, as text.
                let mut cut = Vec::new();
                let mut at = 0;
                let mut through = 0;
                for (i, &id) in ids.iter().enumerate() {
                    let n = t.token_bytes(id).unwrap().len();
                    if at + n <= start {
                        cut.push(id);
                    } else if at < start {
                        cut.extend(stream[at..start].iter().map(|&b| byte_id(b)));
                    }
                    if at < end {
                        through = i + 1;
                    }
                    at += n;
                }
                let mut reference = decode(model.clone(), qwen4_output(thinks, with_tools), &[], &cut, &[cut.len()], EngineFinish::Stop);
                reference.completion_tokens = through as u32;
                reference.stopped = true;
                reference
            }
        };
        prop_assert_eq!(got, expected, "stops {:?}", stops);
    }
}

/// The same output with the same stops, read by Qwen3.8's text decoder and by Qwen4's id
/// decoder: one tag set, one rule. Every stop drawn from the output (each substring of
/// up to 12 characters) and the tags' names and parts.
#[test]
fn a_stop_reads_as_on_qwen3_8() {
    let qwen38 = qwen_loaded();
    let qwen4 = qwen4_loaded();
    let declared = eidola_engine_chat::json::parse(&tools().to_string()).unwrap();
    let call = |query: &str| {
        format!(
            "<tool_call>\n<function=lookup>\n<parameter=query>\n{query}\n</parameter>\n\
             <parameter=limit>\n2\n</parameter>\n</function>\n</tool_call>"
        )
    };
    let outputs = [
        "I think so.</think>The answer is é 42.".to_string(),
        format!("plan</think>Let me look.{}", call("value")),
        format!("a</think>{}{}", call("x"), call("y")),
    ];
    for output in &outputs {
        let text = format!("{output}<|im_end|>");
        let q38 = qwen38.tokenizer().encode(&text).unwrap();
        let q4 = tokenizer().encode_with_specials(&text).unwrap();
        let read = |stop: &[&str], one_by_one: bool| {
            let q38 = decode(
                qwen38.clone(),
                Decoding::Text(OutputConfig::qwen3_8(
                    None,
                    Some(ToolSchemas::from_tools(&declared)),
                )),
                stop,
                &q38,
                &[if one_by_one { 1 } else { q38.len() }],
                EngineFinish::Stop,
            );
            let q4 = decode(
                qwen4.clone(),
                qwen4_output(true, true),
                stop,
                &q4,
                &[if one_by_one { 1 } else { q4.len() }],
                EngineFinish::Stop,
            );
            (q38, q4)
        };
        let compare = |q38: Out, q4: Out, stop: &[&str]| {
            let strip = |o: Out| (o.reasoning, o.content, o.calls, o.finish, o.stopped);
            assert_eq!(strip(q38), strip(q4), "{output:?} stop {stop:?}");
        };
        // Without a stop the two read the output alike.
        let (q38, q4) = read(&[], true);
        assert!(!q4.reasoning.is_empty() && q4.finish.is_some());
        compare(q38, q4, &[]);

        let chars: Vec<(usize, char)> = output.char_indices().collect();
        let mut stops: Vec<String> = [
            "</think>",
            "think>",
            "</th",
            "<tool_call>",
            "tool_call>",
            "</tool_call>",
            "</tool",
            "\n",
            "<|im_end|>",
        ]
        .map(String::from)
        .to_vec();
        for (i, &(start, _)) in chars.iter().enumerate() {
            for len in 1..=12 {
                let end = chars.get(i + len).map_or(output.len(), |&(at, _)| at);
                stops.push(output[start..end].to_string());
                if end == output.len() {
                    break;
                }
            }
        }
        for stop in &stops {
            for one_by_one in [true, false] {
                let (q38, q4) = read(&[stop.as_str()], one_by_one);
                compare(q38, q4, &[stop]);
            }
        }
    }
}

/// Stops cut inside the reasoning, at its tag, inside the answer and inside a call's
/// markup; a stop after a completed call ends with `tool_calls`; usage counts through
/// the token that completed the match. Empty and repeated sequences change nothing.
#[test]
fn where_a_stop_falls() {
    let model = qwen4_loaded();
    let t = tokenizer();
    let output = "plan it</think>Answer: <tool_call>\n<function=lookup>\n<parameter=query>\n\
                  v\n</parameter>\n</function>\n</tool_call> then more";
    let ids = t.encode_with_specials(output).unwrap();
    let run = |stop: &[&str]| {
        decode(
            model.clone(),
            qwen4_output(true, true),
            stop,
            &ids,
            &[1],
            EngineFinish::Length,
        )
    };
    let through = |text: &str| t.encode_with_specials(text).unwrap().len() as u32;

    let o = run(&["it"]);
    assert_eq!((o.reasoning.as_str(), o.content.as_str()), ("plan ", ""));
    assert_eq!(
        (o.finish, o.continuable, o.stopped),
        (Some("stop"), None, true)
    );
    assert_eq!(o.completion_tokens, through("plan it"));

    // The `</think>` id's name, whole or cut.
    let o = run(&["</think>"]);
    assert_eq!((o.reasoning.as_str(), o.content.as_str()), ("plan it", ""));
    assert_eq!(o.completion_tokens, through("plan it</think>"));
    let o = run(&["think>Ans"]);
    assert_eq!(o.reasoning, "plan it</");

    let o = run(&["wer"]);
    assert_eq!(
        (o.reasoning.as_str(), o.content.as_str()),
        ("plan it", "Ans")
    );

    // A stop that is the call tag's name ends before it; one inside the call's markup
    // leaves the block open, given out as content.
    let o = run(&["<tool_call>"]);
    assert_eq!((o.content.as_str(), o.calls.len()), ("Answer: ", 0));
    let o = run(&["query>"]);
    assert_eq!(
        o.content,
        "Answer: <tool_call>\n<function=lookup>\n<parameter="
    );
    assert_eq!((o.finish, o.calls.len()), (Some("stop"), 0));

    // After the call: `tool_calls`, the call given out.
    let o = run(&["more"]);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.content, "Answer:  then ");
    assert_eq!((o.finish, o.stopped), (Some("tool_calls"), true));
    assert_eq!(o.completion_tokens, ids.len() as u32);

    // Empty sequences are none at all; a repeated one is one.
    let plain = run(&[]);
    assert_eq!(plain.finish, Some("length"));
    assert_eq!(plain.continuable, Some(false));
    assert_eq!(run(&[""]), plain);
    assert_eq!(run(&["wer", "wer"]), run(&["wer"]));
    // One that never matches holds back and then releases everything, at the end of
    // the output too.
    assert_eq!(run(&["</tool_call> then less"]), plain);
    assert_eq!(run(&["more and"]), plain);
}

fn parse_chunks(events: &[String]) -> Vec<Value> {
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect()
}

/// On the node: a stop taken from the middle of the model's reasoning ends the answer
/// there, streamed or not, with `stop` and the tokens counted to it, and cancels the
/// request in the engine.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_ends_the_answer_and_the_request() {
    let node = TestNode::start_qwen4(&[]).await;
    let max = 32;
    let request = |max: u32| {
        json!({
            "model": QWEN4_MODEL_ID,
            "messages": [{"role": "user", "content": "Tell me about the quick brown fox."}],
            "max_completion_tokens": max,
            "temperature": 0.0,
        })
    };
    let (status, full) = node.chat_json(&request(max)).await;
    assert_eq!(status, 200, "{full}");
    let reasoning = full["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("")
        .to_string();
    // Three characters from the middle that are the model's own bytes (no U+FFFD the
    // decoding put in place of invalid ones).
    let chars: Vec<char> = reasoning.chars().collect();
    assert!(chars.len() >= 8, "{reasoning:?}");
    let stop = (chars.len() / 2..chars.len() - 3)
        .map(|i| chars[i..i + 3].iter().collect::<String>())
        .find(|s: &String| !s.contains('\u{fffd}'))
        .expect("three whole characters");
    let cut = reasoning.find(&stop).unwrap();

    let mut body = request(16 * max);
    body["stop"] = json!([stop, "\u{1}never\u{1}"]);
    for stream in [false, true] {
        let (text, finish, usage) = if stream {
            let chunks = parse_chunks(&node.chat_stream(&body).await);
            let mut text = String::new();
            let mut finish = Value::Null;
            for c in &chunks {
                if let Some(ch) = c["choices"].get(0) {
                    text.push_str(ch["delta"]["reasoning_content"].as_str().unwrap_or(""));
                    assert!(ch["delta"]["content"].as_str().unwrap_or("").is_empty());
                    if !ch["finish_reason"].is_null() {
                        finish = ch["finish_reason"].clone();
                    }
                }
            }
            (text, finish, chunks.last().unwrap()["usage"].clone())
        } else {
            let (status, v) = node.chat_json(&body).await;
            assert_eq!(status, 200, "{v}");
            let m = &v["choices"][0]["message"];
            assert!(m["content"].as_str().unwrap_or("").is_empty(), "{v}");
            (
                m["reasoning_content"].as_str().unwrap_or("").to_string(),
                v["choices"][0]["finish_reason"].clone(),
                v["usage"].clone(),
            )
        };
        assert_eq!(text, reasoning[..cut], "stream={stream}");
        assert_eq!(finish, "stop");
        assert!(finish != "length");
        let used = usage["completion_tokens"].as_u64().unwrap();
        assert!(used >= 1 && used < max as u64, "{used}");
    }
    let s = node
        .wait_for(Duration::from_secs(5), |s| s.in_engine == 0)
        .await;
    assert_eq!(s.cancelled, 2, "{s:?}");
}
